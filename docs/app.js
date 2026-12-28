"use strict";

/**
 * SOI_Bench Web Recommendation Agent
 * 100% client-side port of `soi_bench_agent` (deterministic benchmark retrieval
 * across 44 methods, 118 datasets, and 314 scenarios + optional BYOK OpenAI API).
 */

const TASK_ALIASES = {
  matching: ["matching", "match", "slice matching", "spatial alignment matching"],
  embedding: ["embedding", "integration", "joint embedding", "batch correction", "clustering"],
  mapping: ["mapping", "coordinate", "registration", "stacking", "3d reconstruction"],
  multiomics: ["multiomics", "multi omics", "multi-omics", "rna protein", "atac rna", "spatial multiomics"],
};

const PRIORITY_ALIASES = {
  accuracy: ["accuracy", "accurate", "best", "strongest", "highest score", "most accurate"],
  speed: ["speed", "fast", "faster", "runtime", "quick"],
  memory: ["memory", "ram", "lightweight", "resource efficient"],
  balanced: ["balanced", "tradeoff", "default"],
};

const INTEGRATION_MODE_ALIASES = {
  "cross-slice": ["cross-slice", "cross slice", "between slices", "slice-to-slice", "slice to slice"],
  multiomics_one_slice: [
    "multiomics one-slice",
    "multiomics one slice",
    "one-slice multiomics",
    "one slice multiomics",
    "single-slice multiomics",
    "single slice multiomics",
    "same slice multiomics",
    "same-slice multiomics",
    "within one slice",
    "within-slice multiomics",
  ],
  multiomics_cross_slice: [
    "multiomics cross-slice",
    "multiomics cross slice",
    "cross-slice multiomics",
    "cross slice multiomics",
    "multiomics across slices",
    "across-slice multiomics",
    "across slice multiomics",
  ],
};

const CHALLENGE_TAG_ALIASES = {
  multi_slice: ["multi-slice", "multi slice", "5 slices", "five slices"],
  rigid_alignment: ["rotation", "rotated", "rigid alignment"],
  partial_overlap: ["partial overlap", "low overlap", "limited overlap"],
  batch_effect: ["batch effect", "batch shift", "pseudocount"],
  non_rigid_deformation: ["deformation", "distortion", "warped", "non-rigid"],
  cross_panel_integration: ["cross-panel", "cross panel", "feature mismatch", "panel variation"],
  statistical_simulation: ["statistical simulation", "model-based simulation", "scdesign3"],
  scale_variation: ["large scale", "large-scale", "scalability", "scale variation"],
  gene_coverage_variation: ["gene coverage", "low gene count", "sparse panel"],
};

const GPU_MODEL_ALIASES = {
  "NVIDIA H200": ["h200", "nvidia h200"],
  "NVIDIA RTX 5000 Ada Generation": [
    "rtx 5000",
    "rtx5000",
    "rtx 5000 ada",
    "rtx5000 ada",
    "nvidia rtx 5000 ada generation",
  ],
};

function normalizeText(val) {
  return String(val || "").toLowerCase().replace(/[^a-z0-9]+/g, "");
}

function escapeRegExp(s) {
  return s.replace(/[.*+?^${}()|[\]\\]/g, "\\$&");
}

function canonicalizeTask(value) {
  if (!value) return null;
  const normalized = String(value).toLowerCase();
  for (const canonical of Object.keys(TASK_ALIASES)) {
    if (new RegExp(`\\b${escapeRegExp(canonical)}\\b`).test(normalized)) return canonical;
  }
  const matches = [];
  for (const [canonical, aliases] of Object.entries(TASK_ALIASES)) {
    for (const alias of aliases) {
      if (new RegExp(`\\b${escapeRegExp(alias)}\\b`).test(normalized)) {
        matches.push([alias.length, canonical]);
      }
    }
  }
  if (!matches.length) return null;
  matches.sort((a, b) => b[0] - a[0]);
  return matches[0][1];
}

function detectPriority(value) {
  if (!value) return null;
  const normalized = String(value).toLowerCase();
  for (const [canonical, aliases] of Object.entries(PRIORITY_ALIASES)) {
    if (canonical === normalized || aliases.some((a) => normalized.includes(a))) {
      return canonical;
    }
  }
  return null;
}

function canonicalizePriority(value) {
  return detectPriority(value) || "balanced";
}

function detectIntegrationMode(value) {
  if (!value) return null;
  const normalized = String(value).toLowerCase();
  for (const [canonical, aliases] of Object.entries(INTEGRATION_MODE_ALIASES)) {
    if (canonical === normalized || aliases.some((a) => normalized.includes(a))) {
      return canonical;
    }
  }
  return null;
}

function detectChallengeTags(value) {
  if (!value) return [];
  const normalized = String(value).toLowerCase();
  const out = [];
  for (const [canonical, aliases] of Object.entries(CHALLENGE_TAG_ALIASES)) {
    if (canonical === normalized || aliases.some((a) => normalized.includes(a))) {
      out.push(canonical);
    }
  }
  return out;
}

function parseFirstInt(re, text) {
  const m = text.match(re);
  return m ? parseInt(m[1].replace(/,/g, ""), 10) : null;
}

function parseFirstFloat(re, text) {
  const m = text.match(re);
  return m ? parseFloat(m[1].replace(/,/g, "")) : null;
}

function createEmptyProfile() {
  return {
    task_type: null,
    integration_mode: null,
    technology: null,
    species: null,
    tissue: null,
    sample_count: null,
    modality_count: null,
    num_locations: null,
    num_features: null,
    challenge_tags: [],
    priority: "balanced",
    max_runtime_minutes: null,
    max_memory_gb: null,
    avoid_high_memory: false,
    avoid_deep_learning: false,
    extra_notes: [],
  };
}

function supportingSignalCount(p) {
  const fields = [
    p.integration_mode,
    p.technology,
    p.species,
    p.tissue,
    p.sample_count,
    p.modality_count,
    p.num_locations,
    p.num_features,
  ];
  let count = fields.filter((v) => v !== null && v !== undefined && v !== "").length;
  if (p.challenge_tags && p.challenge_tags.length > 0) count += 1;
  return count;
}

class ProfileParser {
  constructor(kb) {
    const profiles = Object.values(kb.dataset_profiles);
    this.technologies = Array.from(
      new Set(profiles.map((p) => p.technology).filter(Boolean))
    ).sort((a, b) => b.length - a.length || a.localeCompare(b));
    this.species = Array.from(
      new Set(profiles.map((p) => p.species).filter(Boolean))
    ).sort();
    this.tissues = Array.from(
      new Set(profiles.map((p) => p.tissue).filter(Boolean))
    ).sort((a, b) => b.length - a.length || a.localeCompare(b));
  }

  updateProfile(profile, text) {
    const lowered = text.toLowerCase();
    const normLowered = normalizeText(lowered);
    const taskType = canonicalizeTask(lowered);
    if (taskType) profile.task_type = taskType;

    const intMode = detectIntegrationMode(lowered);
    if (intMode) profile.integration_mode = intMode;

    for (const tech of this.technologies) {
      const nt = normalizeText(tech);
      if (nt && normLowered.includes(nt)) {
        profile.technology = tech;
        break;
      }
    }

    for (const sp of this.species) {
      if (sp && lowered.includes(sp.toLowerCase())) {
        profile.species = sp;
        break;
      }
    }

    for (const tis of this.tissues) {
      if (tis && lowered.includes(tis.toLowerCase())) {
        profile.tissue = tis;
        break;
      }
    }

    const sc = parseFirstInt(/(\d[\d,]*)\s*(?:slices|samples|sections|slides)/i, text);
    if (sc !== null) profile.sample_count = sc;

    const mc = parseFirstInt(/(\d[\d,]*)\s*(?:modalities|assays|omics|layers)/i, text);
    if (mc !== null) profile.modality_count = mc;

    const loc = parseFirstInt(/(\d[\d,]*)\s*(?:spots|cells|locations|bins)/i, text);
    if (loc !== null) profile.num_locations = loc;

    const feat = parseFirstInt(/(\d[\d,]*)\s*(?:genes|features|peaks|proteins)/i, text);
    if (feat !== null) profile.num_features = feat;

    const rt = parseFirstFloat(/(?:under|within|<=?)\s*(\d+(?:\.\d+)?)\s*(?:minutes|min)/i, text);
    if (rt !== null) profile.max_runtime_minutes = rt;

    const mem = parseFirstFloat(/(?:under|within|<=?)\s*(\d+(?:\.\d+)?)\s*gb/i, text);
    if (mem !== null) {
      profile.max_memory_gb = mem;
    } else if (
      /avoid[^.;\n]*(?:too much|high|excessive|heavy|large)\s+(?:memory|ram)|too much (?:memory|ram)/i.test(
        lowered
      )
    ) {
      profile.avoid_high_memory = true;
    }

    if (
      lowered.includes("no deep learning") ||
      lowered.includes("avoid deep learning") ||
      lowered.includes("non-deep")
    ) {
      profile.avoid_deep_learning = true;
    }

    const detPrio = detectPriority(lowered);
    if (detPrio !== null) profile.priority = detPrio;

    for (const tag of detectChallengeTags(lowered)) {
      if (!profile.challenge_tags.includes(tag)) profile.challenge_tags.push(tag);
    }

    if (!taskType && text.trim()) profile.extra_notes.push(text.trim());
    return profile;
  }
}

class Recommender {
  constructor(kb) {
    this.kb = kb;
  }

  missingFields(profile) {
    const missing = [];
    if (!profile.task_type) missing.push("task_type");
    if (profile.task_type === "multiomics" && !profile.integration_mode) missing.push("integration_mode");
    if (supportingSignalCount(profile) < 2) {
      if (!profile.technology) missing.push("technology");
      if (!profile.species) missing.push("species");
      if (!profile.tissue) missing.push("tissue");
      if (!profile.num_locations) missing.push("num_locations");
      if (profile.task_type === "multiomics" && !profile.modality_count) missing.push("modality_count");
    }
    return Array.from(new Set(missing));
  }

  canRecommend(profile) {
    return profile.task_type !== null && supportingSignalCount(profile) >= 2;
  }

  rangeSimilarity(requested, observed, weight) {
    if (!requested || !observed) return 0.0;
    const ratio = Math.min(requested, observed) / Math.max(requested, observed);
    return Math.round(ratio * weight * 10000) / 10000;
  }

  datasetSimilarity(profile, dp, origin) {
    let score = 0.0;
    if (origin === "experiment") score += 0.5;
    const intMode = dp.integration_mode;
    if (profile.integration_mode && intMode) {
      if (profile.integration_mode === intMode) score += 2.5;
      else if (profile.integration_mode.startsWith("multiomics") && intMode.startsWith("multiomics")) score += 1.0;
    }
    if (profile.technology && dp.technology) {
      if (normalizeText(profile.technology) === normalizeText(dp.technology)) score += 4.0;
      else if (normalizeText(dp.technology).includes(normalizeText(profile.technology))) score += 2.5;
    }
    if (profile.species && dp.species && profile.species === dp.species) score += 2.0;
    if (profile.tissue && dp.tissue && profile.tissue === dp.tissue) score += 2.0;
    if (profile.sample_count && dp.sample_count) {
      score += Math.max(0.0, 1.5 - Math.abs(profile.sample_count - dp.sample_count) * 0.4);
    }
    if (profile.modality_count && dp.modality_count) {
      score += Math.max(0.0, 1.5 - Math.abs(profile.modality_count - dp.modality_count) * 0.4);
    }
    if (profile.challenge_tags && profile.challenge_tags.length > 0) {
      const dsTags = new Set(dp.challenge_tags || []);
      let overlap = 0;
      for (const t of new Set(profile.challenge_tags)) if (dsTags.has(t)) overlap += 1;
      score += overlap * 1.0;
    }
    score += this.rangeSimilarity(profile.num_locations, dp.num_locations && dp.num_locations.median, 2.0);
    score += this.rangeSimilarity(profile.num_features, dp.num_features && dp.num_features.median, 1.0);
    return score;
  }

  methodPreferenceScore(profile, me) {
    const base = Number(me.score_overall);
    const rt = me.resource && me.resource.mean_runtime_seconds;
    const mem = me.resource && me.resource.mean_peak_rss_gb;
    const rtBonus = rt !== null && rt !== undefined ? Math.max(0.0, 1.0 - Math.min(rt / 1800.0, 1.0)) : 0.0;
    const memBonus = mem !== null && mem !== undefined ? Math.max(0.0, 1.0 - Math.min(mem / 64.0, 1.0)) : 0.0;

    let score;
    if (profile.priority === "accuracy") score = base * 0.85 + rtBonus * 0.05 + memBonus * 0.1;
    else if (profile.priority === "speed") score = base * 0.55 + rtBonus * 0.35 + memBonus * 0.1;
    else if (profile.priority === "memory") score = base * 0.55 + rtBonus * 0.1 + memBonus * 0.35;
    else score = base * 0.7 + rtBonus * 0.15 + memBonus * 0.15;

    if (profile.avoid_deep_learning && me.deep_learning) score -= 0.12;
    return score;
  }

  violatesHardConstraints(profile, rec) {
    if (profile.avoid_deep_learning && rec.deep_learning) return true;
    if (profile.avoid_high_memory && rec.average_peak_rss_gb !== null && rec.average_peak_rss_gb > 64.0) return true;
    if (profile.max_runtime_minutes !== null && profile.max_runtime_minutes !== undefined) {
      if (rec.average_runtime_seconds === null || rec.average_runtime_seconds > profile.max_runtime_minutes * 60.0) {
        return true;
      }
    }
    if (profile.max_memory_gb !== null && profile.max_memory_gb !== undefined) {
      if (rec.average_peak_rss_gb === null || rec.average_peak_rss_gb > profile.max_memory_gb) {
        return true;
      }
    }
    return false;
  }

  matchesExactPanelCriteria(profile, rankingEntry) {
    if (!profile.task_type || rankingEntry.task_type !== profile.task_type) return false;
    const dp = rankingEntry.dataset_profile || {};
    if (profile.integration_mode && dp.integration_mode !== profile.integration_mode) return false;
    if (profile.technology) {
      if (!dp.technology || normalizeText(dp.technology) !== normalizeText(profile.technology)) return false;
    }
    if (profile.species) {
      if (!dp.species || dp.species !== profile.species) return false;
    }
    if (profile.tissue) {
      if (!dp.tissue || dp.tissue !== profile.tissue) return false;
    }
    if (profile.num_locations !== null && profile.num_locations !== undefined) {
      const req = Number(profile.num_locations);
      if (!Number.isFinite(req) || req < 200 || req > 250000) return false;
      const med = dp.num_locations && dp.num_locations.median;
      if (!med) return false;
      const ratio = Math.max(req, med) / Math.min(req, med);
      if (ratio > 5.0) return false;
    }
    return true;
  }

  scoreCandidates(profile, candidates, allowZeroSimFallback = true) {
    const scored = [];
    for (const c of candidates) {
      const sim = this.datasetSimilarity(profile, c.dataset_profile, c.origin);
      if (sim > 0) scored.push([sim, c]);
    }
    scored.sort((a, b) => b[0] - a[0]);

    let matched;
    if (scored.length > 0) {
      const topSim = scored[0][0];
      const topTier = scored.slice(0, 5).filter((item) => item[0] >= topSim - 0.75);
      if (scored.length > topTier.length && topSim - scored[topTier.length][0] >= 1.0) {
        matched = topTier;
      } else {
        matched = scored.slice(0, 5);
      }
    } else if (allowZeroSimFallback) {
      matched = candidates.slice(0, 5).map((c) => [0.5, c]);
    } else {
      matched = [];
    }

    const buckets = new Map();
    for (const [sim, ds] of matched) {
      for (const me of ds.all_methods) {
        const w = this.methodPreferenceScore(profile, me) * sim;
        if (!buckets.has(me.method)) {
          buckets.set(me.method, {
            method: me.method,
            weighted_score: 0.0,
            evidence_count: 0,
            matched_datasets: [],
            deep_learning: me.deep_learning,
            runtime_seconds: [],
            peak_rss_gb: [],
          });
        }
        const b = buckets.get(me.method);
        b.weighted_score += w;
        b.evidence_count += 1;
        b.deep_learning = me.deep_learning;
        b.matched_datasets.push({
          dataset_id: ds.dataset_id,
          score_overall: me.score_overall,
          rank: me.rank,
          similarity: Math.round(sim * 10000) / 10000,
        });
        if (me.resource && me.resource.mean_runtime_seconds !== null) {
          b.runtime_seconds.push(me.resource.mean_runtime_seconds);
        }
        if (me.resource && me.resource.mean_peak_rss_gb !== null) {
          b.peak_rss_gb.push(me.resource.mean_peak_rss_gb);
        }
      }
    }

    const recommendations = Array.from(buckets.values())
      .map((p) => {
        const sortedDs = p.matched_datasets
          .slice()
          .sort((a, b) => a.rank - b.rank || b.similarity - a.similarity)
          .slice(0, 3);
        const avgRt =
          p.runtime_seconds.length > 0
            ? Math.round((p.runtime_seconds.reduce((s, x) => s + x, 0) / p.runtime_seconds.length) * 1000) / 1000
            : null;
        const avgMem =
          p.peak_rss_gb.length > 0
            ? Math.round((p.peak_rss_gb.reduce((s, x) => s + x, 0) / p.peak_rss_gb.length) * 1000) / 1000
            : null;
        return {
          method: p.method,
          weighted_score: Math.round(p.weighted_score * 1e6) / 1e6,
          evidence_count: p.evidence_count,
          deep_learning: p.deep_learning,
          matched_datasets: sortedDs,
          average_runtime_seconds: avgRt,
          average_peak_rss_gb: avgMem,
        };
      })
      .sort((a, b) => b.weighted_score - a.weighted_score);

    const filteredOut = [];
    const finalRecs = [];
    for (const item of recommendations) {
      if (this.violatesHardConstraints(profile, item)) {
        filteredOut.push(item);
        continue;
      }
      if (finalRecs.length < 3) finalRecs.push(item);
    }

    const matchedDatasets = matched.map(([sim, ds]) => ({
      dataset_id: ds.dataset_id,
      task_type: ds.task_type,
      similarity: Math.round(sim * 10000) / 10000,
      technology: ds.dataset_profile.technology,
      species: ds.dataset_profile.species,
      tissue: ds.dataset_profile.tissue,
      integration_mode: ds.dataset_profile.integration_mode,
      challenge_tags: ds.dataset_profile.challenge_tags || [],
      sample_count: ds.dataset_profile.sample_count,
      top_methods: ds.top_methods.slice(0, 3),
    }));

    return {
      matched_datasets: matchedDatasets,
      recommended_methods: finalRecs,
      discarded_methods: filteredOut.slice(0, 5),
      summary: {
        task_type: profile.task_type,
        integration_mode: profile.integration_mode,
        challenge_tags: profile.challenge_tags,
        priority: profile.priority,
        used_exact_constraints: {
          max_runtime_minutes: profile.max_runtime_minutes,
          max_memory_gb: profile.max_memory_gb,
          avoid_high_memory: profile.avoid_high_memory,
          avoid_deep_learning: profile.avoid_deep_learning,
        },
      },
    };
  }

  recommend(profile) {
    const candidates = this.kb.dataset_rankings.filter((r) => r.task_type === profile.task_type);
    return this.scoreCandidates(profile, candidates, true);
  }

  recommendExactPanel(profile) {
    if (!profile.task_type) {
      return {
        status: "missing_task",
        matched_datasets: [],
        recommended_methods: [],
        discarded_methods: [],
      };
    }
    const exactCandidates = this.kb.dataset_rankings.filter((r) => this.matchesExactPanelCriteria(profile, r));
    if (exactCandidates.length === 0) {
      return {
        status: "no_exact_dataset",
        matched_datasets: [],
        recommended_methods: [],
        discarded_methods: [],
      };
    }
    const scored = this.scoreCandidates(profile, exactCandidates, true);
    if (scored.recommended_methods.length === 0) {
      return {
        status: "no_method_after_constraints",
        ...scored,
      };
    }
    return {
      status: "ok",
      ...scored,
    };
  }
}

function buildFollowUpQuestions(missingFields) {
  const labels = {
    task_type: "Which integration task do you need: matching, embedding, mapping, or multiomics integration?",
    integration_mode: "Is your case cross-slice, one-slice multiomics, or cross-slice multiomics?",
    technology:
      "Which spatial technology are you using, for example Visium, MERFISH, Stereo-seq, Xenium, or Visium Omics?",
    species: "Which species is your dataset from?",
    tissue: "Which tissue or organ is the dataset from?",
    num_locations: "Roughly how many spatial locations or spots does each sample contain?",
    modality_count: "How many modalities or omics layers are you integrating?",
  };
  const prompts = missingFields
    .slice(0, 3)
    .map((f) => labels[f])
    .filter(Boolean);
  if (!prompts.length) {
    prompts.push("Please share the task type, technology, and approximate dataset size so I can match the benchmark.");
  }
  return ["I need a bit more detail before I can map your case to the benchmark.", ...prompts.map((p) => `- ${p}`)].join(
    "\n"
  );
}

function renderRuleBasedAnswer(profile, result, leadIn = null) {
  const lines = [];
  if (leadIn) lines.push(leadIn, "");
  lines.push(
    "## Recommendation",
    `Task: \`${profile.task_type}\` | Integration mode: \`${profile.integration_mode || "unspecified"}\` | Priority: \`${profile.priority}\``,
    ""
  );
  if (!result.recommended_methods.length) {
    lines.push("No benchmarked methods met all strict resource constraints.");
    const lightest = result.discarded_methods
      .filter((m) => m.average_peak_rss_gb !== null)
      .sort((a, b) => a.average_peak_rss_gb - b.average_peak_rss_gb)
      .slice(0, 3);
    if (lightest.length) {
      lines.push("", "Closest lightweight alternatives:");
      lightest.forEach((m, i) => {
        lines.push(`${i + 1}. \`${m.method}\` (~${m.average_peak_rss_gb} GB peak RSS)`);
      });
    }
  } else {
    result.recommended_methods.forEach((m, idx) => {
      const dsBits = m.matched_datasets
        .map((d) => `${d.dataset_id} (rank ${d.rank}, score ${d.score_overall.toFixed(3)})`)
        .join(", ");
      const memBit = m.average_peak_rss_gb !== null ? `, ~${m.average_peak_rss_gb.toFixed(2)} GB RAM` : "";
      const rtBit = m.average_runtime_seconds !== null ? `, ~${m.average_runtime_seconds.toFixed(1)}s` : "";
      lines.push(`${idx + 1}. **\`${m.method}\`** (weighted score \`${m.weighted_score}\`${memBit}${rtBit}) | Evidence: ${dsBits}`);
    });
  }
  return lines.join("\n");
}

class WebConversationAgent {
  constructor(kb) {
    this.kb = kb;
    this.profile = createEmptyProfile();
    this.history = [];
    this.hasDeliveredRecommendation = false;
    this.parser = new ProfileParser(kb);
    this.recommender = new Recommender(kb);
    this.lastWarning = null;
  }

  reset() {
    this.profile = createEmptyProfile();
    this.history = [];
    this.hasDeliveredRecommendation = false;
    this.lastWarning = null;
  }

  isGpuQuestion(msg) {
    const l = msg.toLowerCase();
    return ["gpu", "vram", "cuda", "h200", "rtx", "a100", "h100", "显卡", "显存"].some((k) => l.includes(k));
  }

  isFollowUpTurn(msg) {
    if (!this.hasDeliveredRecommendation) return false;
    const s = msg.trim();
    if (!s) return false;
    const l = s.toLowerCase();
    if (s.includes("?") || s.includes("？")) return true;
    const prefixes = [
      "why", "what if", "how", "which", "can", "could", "would", "should", "then", "if ",
      "why not", "how about", "introduce", "explain", "describe", "tell me about", "summarize", "compare",
      "那", "那如果", "如果", "为什么", "怎么", "是否", "能不能", "可不可以",
    ];
    return prefixes.some((p) => l.startsWith(p));
  }

  wantsRecommendation(msg) {
    const l = msg.toLowerCase().trim();
    return [
      /\brecommend\b/, /\bbest\b/, /\btop\b/, /\bwhich method\b/, /\bwhat method\b/,
      /\bshould i use\b/, /\bpriority\b/, /\bchoose\b/, /推荐/, /哪个好/, /哪种方法/, /怎么选/,
    ].some((re) => re.test(l));
  }

  relevantExperimentalRankings(result) {
    const ids = new Set(result.matched_datasets.map((d) => d.dataset_id));
    return this.kb.dataset_rankings.filter(
      (r) => ids.has(r.dataset_id) && r.task_type === this.profile.task_type && r.origin === "experiment"
    );
  }

  extractMethodMentions(msg, rankings) {
    const norm = normalizeText(msg);
    const cands = new Set();
    for (const r of rankings) for (const m of r.all_methods) cands.add(m.method);
    const matches = Array.from(cands).filter((m) => norm.includes(normalizeText(m)));
    matches.sort((a, b) => b.length - a.length);
    return matches;
  }

  resolveMethodForFollowUp(msg, result) {
    if (!result) return null;
    const rankings = this.relevantExperimentalRankings(result);
    const mentions = this.extractMethodMentions(msg, rankings);
    if (mentions.length > 0) {
      const target = mentions[0];
      for (const item of [...result.recommended_methods, ...result.discarded_methods]) {
        if (item.method === target) return item;
      }
      const rss = [], rt = [], ds = [];
      for (const r of rankings) {
        for (const me of r.all_methods) {
          if (me.method === target) {
            ds.push({ dataset_id: r.dataset_id, rank: me.rank, score_overall: me.score_overall });
            if (me.resource && me.resource.mean_peak_rss_gb !== null) rss.push(me.resource.mean_peak_rss_gb);
            if (me.resource && me.resource.mean_runtime_seconds !== null) rt.push(me.resource.mean_runtime_seconds);
          }
        }
      }
      if (ds.length > 0) {
        return {
          method: target,
          average_peak_rss_gb: rss.length ? rss.reduce((a, b) => a + b, 0) / rss.length : null,
          average_runtime_seconds: rt.length ? rt.reduce((a, b) => a + b, 0) / rt.length : null,
          matched_datasets: ds,
        };
      }
    }
    return result.recommended_methods[0] || null;
  }

  buildHardwareGuidance(msg, result) {
    const rankings = this.relevantExperimentalRankings(result);
    const mentions = this.extractMethodMentions(msg, rankings);
    const targets = mentions.length ? mentions : result.recommended_methods.slice(0, 3).map((m) => m.method);
    const norm = normalizeText(msg);
    const mentionedGpus = Object.entries(GPU_MODEL_ALIASES)
      .filter(([canon, aliases]) => [canon, ...aliases].some((a) => norm.includes(normalizeText(a))))
      .map(([canon]) => canon);

    const observations = [];
    for (const method of targets) {
      const gpus = new Set();
      const dsIds = [];
      for (const r of rankings) {
        for (const me of r.all_methods) {
          if (me.method === method && me.resource && me.resource.gpu_models && me.resource.gpu_models.length) {
            me.resource.gpu_models.forEach((g) => gpus.add(g));
            dsIds.push(r.dataset_id);
          }
        }
      }
      if (!gpus.size && !dsIds.length) continue;
      const sortedGpus = Array.from(gpus).sort();
      observations.push({
        method,
        matched_dataset_ids: Array.from(new Set(dsIds)).sort(),
        successful_gpu_models: sortedGpus,
        reference_gpu_model: sortedGpus.length === 1 ? sortedGpus[0] : null,
        observed_on_mentioned_gpu_models: mentionedGpus.filter((m) => sortedGpus.includes(m)),
        not_observed_on_mentioned_gpu_models: mentionedGpus.filter((m) => !sortedGpus.includes(m)),
      });
    }
    return {
      gpu_question: true,
      mentioned_gpu_models: mentionedGpus,
      method_observations: observations,
    };
  }

  renderNaturalFollowUp(msg, result) {
    const l = msg.toLowerCase();
    if (this.isGpuQuestion(msg)) {
      const g = this.buildHardwareGuidance(msg, result);
      if (g.method_observations.length) {
        const first = g.method_observations[0];
        const models = first.successful_gpu_models.join(", ") || "the observed benchmark GPUs";
        const ds = first.matched_dataset_ids.slice(0, 3).join(", ");
        let s = `${first.method} was observed to run on ${models} in the closest matched experimental benchmarks`;
        if (ds) s += ` (${ds})`;
        s += ".";
        if (first.not_observed_on_mentioned_gpu_models.length) {
          s += ` ${first.not_observed_on_mentioned_gpu_models.join(", ")} was not observed in those matched experimental runs.`;
        }
        return s;
      }
      return "No GPU-specific observation was recorded for this CPU/R method on the matched experimental datasets.";
    }
    if (l.includes("memory") || l.includes("ram")) {
      const m = this.resolveMethodForFollowUp(msg, result);
      if (m) {
        let s =
          m.average_peak_rss_gb !== null
            ? `${m.method} used about ${m.average_peak_rss_gb.toFixed(2)} GB average peak RSS in the closest matched benchmark runs.`
            : `${m.method} was evaluated on the closest matched benchmark runs without a recorded RSS figure.`;
        if (m.matched_datasets && m.matched_datasets.length) {
          const bits = m.matched_datasets
            .slice(0, 3)
            .map((d) => `${d.dataset_id} (rank ${d.rank}, score ${d.score_overall.toFixed(3)})`)
            .join(", ");
          s += ` The strongest supporting runs were ${bits}.`;
        }
        return s;
      }
    }
    if (l.includes("runtime") || l.includes("time") || l.includes("fast") || l.includes("slow")) {
      const m = this.resolveMethodForFollowUp(msg, result);
      if (m && m.average_runtime_seconds !== null) {
        return `${m.method} averaged ${m.average_runtime_seconds.toFixed(1)} seconds of runtime across the closest matched benchmark datasets.`;
      }
    }
    if (l.includes("introduce") || l.includes("describe") || l.includes("summarize")) {
      const mds = result.matched_datasets.slice(0, 3);
      return (
        "The closest matched benchmark datasets are: " +
        mds
          .map((d) => {
            const tops = d.top_methods.map((t) => t.method).join(", ");
            return `\`${d.dataset_id}\` (${d.species} ${d.tissue || ""} ${d.technology}, ${d.task_type}, ${d.sample_count} samples; top methods: ${tops})`;
          })
          .join("; ") +
        "."
      );
    }
    const top = result.recommended_methods.slice(0, 2);
    if (top.length >= 2) {
      return `The top-ranked option is \`${top[0].method}\` because it achieves the highest weighted benchmark score on the closest matched datasets, while \`${top[1].method}\` is the strongest alternative.`;
    }
    return renderRuleBasedAnswer(this.profile, result);
  }

  parseApiError(status, errTxt, model, base) {
    let serverMsg = "";
    try {
      const j = JSON.parse(errTxt);
      serverMsg = (j && j.error && (j.error.message || j.error.code)) || (j && j.message) || "";
    } catch (_) {}
    const detail = (serverMsg || errTxt || "").replace(/\s+/g, " ").trim().slice(0, 180);
    if (status === 401) {
      return `HTTP 401 Invalid API Key (${detail || "authentication failed"}). Check that your API Key matches ${base}.`;
    }
    if (status === 402 || status === 429) {
      return `HTTP ${status} Quota / Balance Limit (${detail || "rate limit or insufficient balance"}).`;
    }
    if (status === 400 || status === 404) {
      return `HTTP ${status} Model or Endpoint Mismatch (${detail || "not found"}). Check that Model "${model}" is valid on ${base} (e.g., use "deepseek-chat" with https://api.deepseek.com/v1).`;
    }
    return `HTTP ${status}${detail ? `: ${detail}` : ""}`;
  }

  async testConnection(apiConfig) {
    const key = (apiConfig && apiConfig.apiKey ? apiConfig.apiKey : "").trim();
    const model = (apiConfig && apiConfig.model ? apiConfig.model : "").trim();
    const base = (apiConfig && apiConfig.baseUrl ? apiConfig.baseUrl : "").trim().replace(/\/+$/, "");

    if (!key) return { ok: false, error: "API Key is empty. Paste your API Key first." };
    if (!model) return { ok: false, error: "Model name is empty (e.g., gpt-5-mini or deepseek-chat)." };
    if (!/^https?:\/\/.+/i.test(base)) {
      return { ok: false, error: "API Base URL must start with https:// or http:// (e.g., https://api.openai.com/v1)." };
    }

    const controller = typeof AbortController !== "undefined" ? new AbortController() : null;
    const timer = controller ? setTimeout(() => controller.abort(), 20000) : null;
    const t0 = Date.now();

    try {
      const resp = await fetch(`${base}/chat/completions`, {
        method: "POST",
        headers: {
          "Content-Type": "application/json",
          Authorization: `Bearer ${key}`,
        },
        body: JSON.stringify({
          model,
          messages: [
            { role: "system", content: "Reply with the single word: OK" },
            { role: "user", content: "Ping" },
          ],
        }),
        signal: controller ? controller.signal : undefined,
      });

      if (!resp.ok) {
        const errTxt = await resp.text();
        return { ok: false, error: this.parseApiError(resp.status, errTxt, model, base) };
      }
      const data = await resp.json();
      if (!data || !Array.isArray(data.choices) || data.choices.length === 0) {
        return { ok: false, error: `Unexpected response format from ${base}/chat/completions (missing choices array).` };
      }
      return {
        ok: true,
        resolvedModel: data.model || model,
        baseUrl: base,
        latencyMs: Math.max(1, Date.now() - t0),
      };
    } catch (err) {
      if (err && err.name === "AbortError") {
        return { ok: false, error: `Connection timed out after 20s when reaching ${base}. Check your network or API Base URL.` };
      }
      return {
        ok: false,
        error: `Cannot reach ${base}/chat/completions (${(err && err.message) || "network or CORS error"}). Check that the API Base URL is correct.`,
      };
    } finally {
      if (timer) clearTimeout(timer);
    }
  }

  async callOpenAI(apiConfig, systemText, userText) {
    const base = (apiConfig.baseUrl || "https://api.openai.com/v1").replace(/\/+$/, "");
    const model = apiConfig.model || "gpt-5-mini";
    const headers = {
      "Content-Type": "application/json",
      Authorization: `Bearer ${apiConfig.apiKey}`,
    };

    // Prefer /chat/completions for universal compatibility across OpenAI and OpenAI-compatible gateways
    const resp = await fetch(`${base}/chat/completions`, {
      method: "POST",
      headers,
      body: JSON.stringify({
        model,
        messages: [
          { role: "system", content: systemText },
          { role: "user", content: userText },
        ],
      }),
    });
    if (!resp.ok) {
      const errTxt = await resp.text();
      throw new Error(this.parseApiError(resp.status, errTxt, model, base));
    }
    const data = await resp.json();
    return (data.choices && data.choices[0] && data.choices[0].message && data.choices[0].message.content) || "";
  }

  extractJsonObject(txt) {
    const s = txt.indexOf("{");
    const e = txt.lastIndexOf("}");
    if (s === -1 || e === -1 || e <= s) throw new Error("No JSON object");
    return JSON.parse(txt.slice(s, e + 1));
  }

  formatProfileSummary(profile) {
    const bits = [];
    if (profile.task_type) bits.push(`Task: \`${profile.task_type}\``);
    if (profile.integration_mode) bits.push(`Mode: \`${profile.integration_mode}\``);
    if (profile.technology) bits.push(`Platform: \`${profile.technology}\``);
    if (profile.species) bits.push(`Species: \`${profile.species}\``);
    if (profile.tissue) bits.push(`Tissue: \`${profile.tissue}\``);
    if (profile.num_locations) bits.push(`Spots/Cells: \`~${profile.num_locations}\``);
    if (profile.max_memory_gb) bits.push(`Memory <= \`${profile.max_memory_gb} GB\``);
    if (profile.avoid_high_memory) bits.push(`Avoid >64 GB RAM`);
    if (profile.avoid_deep_learning) bits.push(`Non-DL only`);
    return bits.join(" · ") || "unspecified filters";
  }

  runPanelLookup(profile) {
    this.lastWarning = null;
    const out = this.recommender.recommendExactPanel(profile);
    const summaryStr = this.formatProfileSummary(profile);

    if (out.status === "missing_task") {
      return {
        text: [
          "## Select an Integration Task",
          "Please select an **Integration Task** (`Embedding`, `Mapping`, `Matching`, or `Multi-omics`) in the right-hand panel before running a benchmark lookup.",
        ].join("\n"),
        result: null,
        responseMode: "panel_notice",
        needApiCta: false,
      };
    }

    if (out.status === "no_exact_dataset") {
      return {
        text: [
          "## No Direct Match in Benchmark",
          `The \`SOI_Bench\` benchmark does not contain a directly evaluated dataset matching your selected filter combination (${summaryStr}).`,
          "- **Recommended next step**: Connect an OpenAI-compatible API key in **API Key Settings** above to ask the **LLM Agent** for cross-scenario reasoning and closest recommended alternatives.",
        ].join("\n"),
        result: null,
        responseMode: "no_match",
        needApiCta: true,
      };
    }

    if (out.status === "no_method_after_constraints") {
      const dsIds = out.matched_datasets.map((d) => `\`${d.dataset_id}\``).join(", ");
      return {
        text: [
          "## No Benchmarked Method Meets All Constraints",
          `Exact benchmark datasets were found (${dsIds}), but no evaluated method satisfied all strict constraints (${summaryStr}).`,
          "- **Recommended next step**: Relax the memory / non-deep-learning filter on the right, or connect an API key above to ask the **LLM Agent** for resource-accuracy trade-off guidance.",
        ].join("\n"),
        result: null,
        responseMode: "no_match",
        needApiCta: true,
      };
    }

    const reply = renderRuleBasedAnswer(profile, out);
    this.hasDeliveredRecommendation = true;
    return {
      text: reply,
      result: out,
      responseMode: "recommendation",
      needApiCta: false,
    };
  }

  async respond(message, apiConfig = null) {
    this.lastWarning = null;
    const useLlm = Boolean(apiConfig && apiConfig.apiKey && apiConfig.apiKey.trim());

    if (!useLlm) {
      return {
        text: [
          "## API Key Required for Free-Text Chat",
          "Free-text conversation is only enabled when connected to an LLM API.",
          "- **To ask questions in natural language**: connect your OpenAI-compatible API key in **API Key Settings** above and send your message again.",
          "- **To query without an API key**: select your dataset attributes in the **right-hand Dataset Profile panel** and click **Run Benchmark Match** (or click one of the preset benchmark scenarios above).",
        ].join("\n"),
        result: null,
        responseMode: "api_required",
        needApiCta: true,
      };
    }

    let responseMode = !this.isFollowUpTurn(message)
      ? "recommendation"
      : this.wantsRecommendation(message)
      ? "follow_up_recommendation"
      : "follow_up_qa";

    const gpuQ = this.isGpuQuestion(message);
    this.history.push({ role: "user", content: message });
    this.profile = this.parser.updateProfile(this.profile, message);

    try {
      const modeRaw = await this.callOpenAI(
        apiConfig,
        this.kb.prompts.classify_intent,
        JSON.stringify({
          has_prior_recommendation: this.hasDeliveredRecommendation,
          profile: this.profile,
          conversation_history: this.history.slice(-8),
          latest_user_message: message,
        })
      );
      try {
        const parsedMode = this.extractJsonObject(modeRaw).response_mode;
        if (["recommendation", "follow_up_recommendation", "follow_up_qa"].includes(parsedMode)) {
          responseMode = parsedMode;
        }
      } catch (_) {}

      const profRaw = await this.callOpenAI(
        apiConfig,
        this.kb.prompts.extract_profile,
        JSON.stringify({ current_profile: this.profile, latest_user_message: message })
      );
      try {
        const parsed = this.extractJsonObject(profRaw);
        this.profile.task_type = canonicalizeTask(parsed.task_type) || this.profile.task_type;
        this.profile.integration_mode = detectIntegrationMode(parsed.integration_mode) || this.profile.integration_mode;
        this.profile.technology = parsed.technology || this.profile.technology;
        this.profile.species = parsed.species || this.profile.species;
        this.profile.tissue = parsed.tissue || this.profile.tissue;
        this.profile.sample_count = parsed.sample_count || this.profile.sample_count;
        this.profile.modality_count = parsed.modality_count || this.profile.modality_count;
        this.profile.num_locations = parsed.num_locations || this.profile.num_locations;
        this.profile.num_features = parsed.num_features || this.profile.num_features;
        if (Array.isArray(parsed.challenge_tags)) {
          for (const rt of parsed.challenge_tags) {
            for (const tag of detectChallengeTags(rt)) {
              if (!this.profile.challenge_tags.includes(tag)) this.profile.challenge_tags.push(tag);
            }
          }
        }
        if (parsed.priority) this.profile.priority = canonicalizePriority(parsed.priority);
        if (parsed.max_runtime_minutes) this.profile.max_runtime_minutes = parsed.max_runtime_minutes;
        if (parsed.max_memory_gb) this.profile.max_memory_gb = parsed.max_memory_gb;
        if (parsed.avoid_deep_learning === true) this.profile.avoid_deep_learning = true;
      } catch (_) {}

      const missing = this.recommender.missingFields(this.profile);
      if (!this.recommender.canRecommend(this.profile)) {
        const clarifyPrompt = [
          this.kb.prompts.system,
          "The user just sent a greeting, general question, or partial dataset description without enough details to match a specific benchmark scenario yet.",
          "Respond naturally and concisely in the user's language as the SOI_Bench recommendation assistant (covering 44 spatial omics integration methods, 118 datasets, and 314 benchmark scenarios across multi-slice embedding, spatial mapping, spot matching, and spatial multi-omics).",
          "Politely ask them for the key missing dataset details needed to match the benchmark.",
        ].join("\n\n");
        const clarifyPayload = JSON.stringify({
          latest_user_message: message,
          current_profile: this.profile,
          missing_fields: missing,
          conversation_history: this.history.slice(-6),
        });
        const clarifyReply = (await this.callOpenAI(apiConfig, clarifyPrompt, clarifyPayload)).trim();
        const finalClarify = clarifyReply || buildFollowUpQuestions(missing);
        this.history.push({ role: "assistant", content: finalClarify });
        return { text: finalClarify, result: null, responseMode: "clarify", needApiCta: false };
      }

      const exactCheck = this.recommender.recommendExactPanel(this.profile);
      const result = exactCheck.status === "ok" ? exactCheck : this.recommender.recommend(this.profile);
      const enrichedMethods = result.recommended_methods.map((m) => ({
        ...m,
        stage: (this.kb.method_meta[m.method] && this.kb.method_meta[m.method].stage) || "Stage 1 (Preregistered)",
      }));

      const exactNote =
        exactCheck.status === "ok"
          ? "Exact benchmark datasets matching the requested categorical parameters were found."
          : "Note: No benchmark dataset matched every requested categorical attribute simultaneously; `matched_datasets` below represent the closest related benchmark scenarios. Explicitly state this to the user and explain how you extrapolated from these nearest benchmark scenarios.";

      const promptBody =
        responseMode === "follow_up_qa" ? this.kb.prompts.follow_up_answer : this.kb.prompts.recommendation_answer;
      const sysPrompt = `${this.kb.prompts.system}\n\n${exactNote}\nNote: Methods labeled 'Stage 2 (Exploratory Analysis)' were added in Stage 2 of this Registered Report; mention this briefly if recommending one.\n\n${promptBody}`;
      const payload = JSON.stringify({
        profile: this.profile,
        exact_benchmark_match: exactCheck.status === "ok",
        latest_user_message: message,
        response_mode: responseMode,
        conversation_history: this.history.slice(-8),
        recommendation_payload: {
          matched_datasets: result.matched_datasets,
          recommended_methods: enrichedMethods,
          discarded_methods: result.discarded_methods,
          summary: result.summary,
          hardware_guidance: gpuQ ? this.buildHardwareGuidance(message, result) : null,
        },
      });
      const llmReply = (await this.callOpenAI(apiConfig, sysPrompt, payload)).trim();
      this.history.push({ role: "assistant", content: llmReply });
      this.hasDeliveredRecommendation = true;
      return { text: llmReply, result, responseMode, needApiCta: false };
    } catch (err) {
      this.history.pop();
      return {
        text: [
          "## API Connection Error",
          `Could not complete the LLM request (\`${err.message}\`).`,
          "- Please check your **API Key**, **Model**, and **API Base URL** in **API Key Settings** above.",
          "- Or click **Clear Key** to switch back to exact right-hand panel benchmark lookup.",
        ].join("\n"),
        result: null,
        responseMode: "api_error",
        needApiCta: true,
      };
    }
  }
}

/* Safe Markdown -> HTML formatter for chat bubbles */
function escapeHtml(str) {
  return String(str)
    .replace(/&/g, "&amp;")
    .replace(/</g, "&lt;")
    .replace(/>/g, "&gt;")
    .replace(/"/g, "&quot;");
}

function formatInline(text) {
  let s = escapeHtml(text);
  s = s.replace(/\*\*([^*]+)\*\*/g, "<strong>$1</strong>");
  s = s.replace(/`([^`]+)`/g, "<code>$1</code>");
  return s;
}

function renderMarkdown(md) {
  const lines = String(md || "").split(/\r?\n/);
  const html = [];
  let inUl = false;
  let inOl = false;

  const closeLists = () => {
    if (inUl) { html.push("</ul>"); inUl = false; }
    if (inOl) { html.push("</ol>"); inOl = false; }
  };

  for (const raw of lines) {
    const line = raw.trim();
    if (!line) {
      closeLists();
      continue;
    }
    if (line.startsWith("## ")) {
      closeLists();
      html.push(`<h2>${formatInline(line.slice(3))}</h2>`);
    } else if (line.startsWith("### ")) {
      closeLists();
      html.push(`<h3>${formatInline(line.slice(4))}</h3>`);
    } else if (/^[-*]\s+/.test(line)) {
      if (inOl) { html.push("</ol>"); inOl = false; }
      if (!inUl) { html.push("<ul>"); inUl = true; }
      html.push(`<li>${formatInline(line.replace(/^[-*]\s+/, ""))}</li>`);
    } else if (/^\d+\.\s+/.test(line)) {
      if (inUl) { html.push("</ul>"); inUl = false; }
      if (!inOl) { html.push("<ol>"); inOl = true; }
      html.push(`<li>${formatInline(line.replace(/^\d+\.\s+/, ""))}</li>`);
    } else {
      closeLists();
      html.push(`<p>${formatInline(line)}</p>`);
    }
  }
  closeLists();
  return html.join("");
}

/* Browser UI Initialization */
const PROVIDER_PRESETS = {
  openai: { model: "gpt-5-mini", baseUrl: "https://api.openai.com/v1" },
  deepseek: { model: "deepseek-chat", baseUrl: "https://api.deepseek.com/v1" },
  openrouter: { model: "openai/gpt-4o-mini", baseUrl: "https://openrouter.ai/api/v1" },
};

function initBrowserUI() {
  if (typeof window === "undefined" || !window.document || !window.SOI_BENCH_KB) return;
  const kb = window.SOI_BENCH_KB;
  const agent = new WebConversationAgent(kb);

  const els = {
    apiToggle: document.getElementById("btn-toggle-api"),
    apiDrawer: document.getElementById("api-drawer"),
    apiProvider: document.getElementById("select-api-provider"),
    apiKey: document.getElementById("input-api-key"),
    apiModel: document.getElementById("input-api-model"),
    apiBase: document.getElementById("input-api-base"),
    apiTestBtn: document.getElementById("btn-test-api"),
    apiClear: document.getElementById("btn-clear-api"),
    apiBanner: document.getElementById("api-status-banner"),
    apiBannerText: document.getElementById("api-status-text"),
    modePill: document.getElementById("mode-indicator"),
    modeText: document.getElementById("mode-text"),
    stream: document.getElementById("messages-stream"),
    input: document.getElementById("chat-input"),
    sendBtn: document.getElementById("btn-send"),
    resetBtn: document.getElementById("btn-reset"),
    pTask: document.getElementById("prof-task"),
    pMode: document.getElementById("prof-mode"),
    pTech: document.getElementById("prof-tech"),
    pSpecies: document.getElementById("prof-species"),
    pTissue: document.getElementById("prof-tissue"),
    pLocs: document.getElementById("prof-locs"),
    pPrio: document.getElementById("prof-priority"),
    pMem: document.getElementById("prof-max-mem"),
    pHighMem: document.getElementById("prof-avoid-high-mem"),
    pNoDl: document.getElementById("prof-avoid-dl"),
    applyProfileBtn: document.getElementById("btn-apply-profile"),
  };

  // Strict 5-state API connection lifecycle: "disconnected" | "untested" | "testing" | "connected" | "failed"
  let apiState = "disconnected";
  let verifiedApiConfig = null;
  let lastApiMessage = "";

  // Populate dynamic dropdowns from KB
  const addOptions = (sel, items) => {
    items.forEach((v) => {
      const opt = document.createElement("option");
      opt.value = v;
      opt.textContent = v;
      sel.appendChild(opt);
    });
  };
  addOptions(els.pTech, agent.parser.technologies.slice().sort());
  addOptions(els.pSpecies, agent.parser.species);
  addOptions(els.pTissue, agent.parser.tissues.slice().sort());

  function isApiConnected() {
    return apiState === "connected" && verifiedApiConfig !== null;
  }

  function openApiSettings() {
    els.apiDrawer.classList.remove("hidden");
    if (!els.apiKey.value.trim()) {
      els.apiKey.focus();
    } else {
      els.apiTestBtn.focus();
    }
  }

  function renderApiStatusUI() {
    els.modePill.classList.remove("llm-active", "llm-pending", "llm-testing", "llm-error");
    els.apiBanner.classList.remove("disconnected", "untested", "testing", "connected", "failed");

    if (apiState === "connected" && verifiedApiConfig) {
      els.modePill.classList.add("llm-active");
      els.modeText.textContent = `API Connected (${verifiedApiConfig.resolvedModel || verifiedApiConfig.model})`;
      els.apiBanner.classList.add("connected");
      els.apiBannerText.textContent =
        lastApiMessage ||
        `Connected & Verified: Model "${verifiedApiConfig.model}" at ${verifiedApiConfig.baseUrl} is active. Free-text LLM chat is unlocked.`;
      els.input.placeholder =
        "API connected! Ask freely about your spatial omics dataset, or follow up on memory, runtime, GPU requirements, or trade-offs...";
      els.apiTestBtn.disabled = false;
      els.apiTestBtn.textContent = "Re-Test API";
    } else if (apiState === "testing") {
      els.modePill.classList.add("llm-testing");
      els.modeText.textContent = "Testing API Connection...";
      els.apiBanner.classList.add("testing");
      els.apiBannerText.textContent = lastApiMessage || "Testing connection to API endpoint...";
      els.input.placeholder = "Waiting for API connection test to finish...";
      els.apiTestBtn.disabled = true;
      els.apiTestBtn.textContent = "Testing...";
    } else if (apiState === "untested") {
      els.modePill.classList.add("llm-pending");
      els.modeText.textContent = "API Untested (Click Test & Connect)";
      els.apiBanner.classList.add("untested");
      els.apiBannerText.textContent =
        'Settings modified (not yet verified). Click "Test & Connect API" to verify your API Key, Model, and Base URL before sending free-text messages.';
      els.input.placeholder =
        'API settings not tested yet — click "Test & Connect API" above first, or use the right-hand panel...';
      els.apiTestBtn.disabled = false;
      els.apiTestBtn.textContent = "Test & Connect API";
    } else if (apiState === "failed") {
      els.modePill.classList.add("llm-error");
      els.modeText.textContent = "API Connection Failed";
      els.apiBanner.classList.add("failed");
      els.apiBannerText.textContent = `Connection Failed: ${lastApiMessage}`;
      els.input.placeholder =
        "API connection failed — fix settings above and click Test & Connect API, or use the right-hand panel...";
      els.apiTestBtn.disabled = false;
      els.apiTestBtn.textContent = "Test & Connect API";
    } else {
      els.modeText.textContent = "API Not Connected (Panel Lookup Only)";
      els.apiBanner.classList.add("disconnected");
      els.apiBannerText.textContent =
        'Not connected. Select a Provider (e.g., OpenAI or DeepSeek), enter your API Key, Model, and Base URL, then click "Test & Connect API" to unlock free-text LLM chat.';
      els.input.placeholder =
        "Connect & test an API key above to ask free-text questions, or select dataset parameters in the right-hand panel...";
      els.apiTestBtn.disabled = false;
      els.apiTestBtn.textContent = "Test & Connect API";
    }
  }

  function markApiModified() {
    verifiedApiConfig = null;
    lastApiMessage = "";
    apiState = els.apiKey.value.trim() ? "untested" : "disconnected";
    renderApiStatusUI();
  }

  async function handleTestAndConnect() {
    const candidate = {
      apiKey: els.apiKey.value.trim(),
      model: els.apiModel.value.trim(),
      baseUrl: els.apiBase.value.trim(),
    };
    apiState = "testing";
    verifiedApiConfig = null;
    lastApiMessage = `Testing connection to model "${candidate.model || "(empty)"}" at ${candidate.baseUrl || "(empty)"}...`;
    renderApiStatusUI();

    const res = await agent.testConnection(candidate);
    if (res.ok) {
      apiState = "connected";
      verifiedApiConfig = {
        apiKey: candidate.apiKey,
        model: candidate.model,
        resolvedModel: res.resolvedModel,
        baseUrl: res.baseUrl,
      };
      lastApiMessage = `Connected & Verified: "${res.resolvedModel}" at ${res.baseUrl} responded in ${res.latencyMs} ms. Free-text LLM conversation is now unlocked.`;
    } else {
      apiState = "failed";
      verifiedApiConfig = null;
      lastApiMessage = res.error;
    }
    renderApiStatusUI();
  }

  els.apiToggle.addEventListener("click", () => els.apiDrawer.classList.toggle("hidden"));

  els.apiProvider.addEventListener("change", () => {
    const preset = PROVIDER_PRESETS[els.apiProvider.value];
    if (preset) {
      els.apiModel.value = preset.model;
      els.apiBase.value = preset.baseUrl;
    }
    markApiModified();
  });

  els.apiKey.addEventListener("input", markApiModified);
  els.apiModel.addEventListener("input", markApiModified);
  els.apiBase.addEventListener("input", () => {
    const url = els.apiBase.value.trim().toLowerCase();
    if (url.includes("api.deepseek.com") && els.apiProvider.value !== "deepseek") {
      els.apiProvider.value = "deepseek";
    } else if (url.includes("api.openai.com") && els.apiProvider.value !== "openai") {
      els.apiProvider.value = "openai";
    } else if (url.includes("openrouter.ai") && els.apiProvider.value !== "openrouter") {
      els.apiProvider.value = "openrouter";
    }
    markApiModified();
  });

  [els.apiKey, els.apiModel, els.apiBase].forEach((inp) => {
    inp.addEventListener("keydown", (e) => {
      if (e.key === "Enter") {
        e.preventDefault();
        handleTestAndConnect();
      }
    });
  });

  els.apiTestBtn.addEventListener("click", handleTestAndConnect);

  els.apiClear.addEventListener("click", () => {
    els.apiKey.value = "";
    verifiedApiConfig = null;
    lastApiMessage = "";
    apiState = "disconnected";
    renderApiStatusUI();
  });

  function syncSidebarFromProfile() {
    const p = agent.profile;
    els.pTask.value = p.task_type || "";
    els.pMode.value = p.integration_mode || "";
    els.pTech.value = p.technology || "";
    els.pSpecies.value = p.species || "";
    els.pTissue.value = p.tissue || "";
    els.pLocs.value = p.num_locations || "";
    els.pPrio.value = p.priority || "balanced";
    els.pMem.value = p.max_memory_gb || "";
    els.pHighMem.checked = Boolean(p.avoid_high_memory);
    els.pNoDl.checked = Boolean(p.avoid_deep_learning);
  }

  function readProfileFromSidebar() {
    agent.profile.task_type = els.pTask.value || null;
    agent.profile.integration_mode = els.pMode.value || null;
    agent.profile.technology = els.pTech.value || null;
    agent.profile.species = els.pSpecies.value || null;
    agent.profile.tissue = els.pTissue.value || null;
    agent.profile.num_locations = els.pLocs.value ? parseInt(els.pLocs.value, 10) : null;
    agent.profile.priority = els.pPrio.value || "balanced";
    agent.profile.max_memory_gb = els.pMem.value ? parseFloat(els.pMem.value) : null;
    agent.profile.avoid_high_memory = els.pHighMem.checked;
    agent.profile.avoid_deep_learning = els.pNoDl.checked;
  }

  function renderEvidenceCards(result) {
    if (!result) return "";
    const methodCards = result.recommended_methods
      .map((m, idx) => {
        const meta = kb.method_meta[m.method] || {};
        const isS2 = (meta.stage || "").includes("Stage 2");
        const stageHtml = isS2
          ? `<span class="stage-tag s2" title="Added in Stage 2 as Exploratory Analysis">Stage 2 · Exploratory</span>`
          : `<span class="stage-tag s1">Stage 1 · Preregistered</span>`;
        const dlText = m.deep_learning ? "Deep Learning" : "Non-DL";
        const memText = m.average_peak_rss_gb !== null ? `${m.average_peak_rss_gb.toFixed(2)} GB RAM` : "RAM N/A";
        const rtText = m.average_runtime_seconds !== null ? `${m.average_runtime_seconds.toFixed(1)}s` : "Time N/A";
        const dsText = m.matched_datasets
          .map((d) => `<code>${escapeHtml(d.dataset_id)}</code> (#${d.rank}, ${d.score_overall.toFixed(3)})`)
          .join(", ");
        const links = [];
        if (meta.github) links.push(`<a href="${escapeHtml(meta.github)}" target="_blank" rel="noopener">GitHub (${escapeHtml(meta.version || "")}) ↗</a>`);
        if (meta.article) links.push(`<a href="${escapeHtml(meta.article)}" target="_blank" rel="noopener">Paper ↗</a>`);
        return `
          <div class="method-card ${idx === 0 ? "rank-1" : ""}">
            <div class="mc-top">
              <div class="mc-name-wrap">
                <span class="mc-rank">#${idx + 1}</span>
                <span class="mc-name">${escapeHtml(m.method)}</span>
              </div>
              ${stageHtml}
            </div>
            <div class="mc-meta">
              <span class="mc-stat">${dlText}</span>
              <span class="mc-stat">${memText}</span>
              <span class="mc-stat">${rtText}</span>
            </div>
            <div class="mc-datasets">Top runs: ${dsText}</div>
            <div class="mc-links">${links.join("")}</div>
          </div>
        `;
      })
      .join("");

    const dsRows = result.matched_datasets
      .slice(0, 4)
      .map((d) => {
        const tops = d.top_methods.map((t) => `${escapeHtml(t.method)} (${t.score_overall.toFixed(2)})`).join(", ");
        return `
          <tr>
            <td><code>${escapeHtml(d.dataset_id)}</code></td>
            <td>${escapeHtml(d.technology || "-")}</td>
            <td>${escapeHtml([d.species, d.tissue].filter(Boolean).join(" · ") || "-")}</td>
            <td>${d.similarity.toFixed(2)}</td>
            <td>${tops}</td>
          </tr>
        `;
      })
      .join("");

    const topName = result.recommended_methods[0] ? result.recommended_methods[0].method : "the top method";
    const discardedMem = result.discarded_methods[0] ? result.discarded_methods[0].method : null;
    const followBtnMem = discardedMem
      ? `<button class="pill-btn followup-chip" data-q="How large memory does ${escapeHtml(discardedMem)} need to run it?">Ask LLM: Memory of ${escapeHtml(discardedMem)}?</button>`
      : `<button class="pill-btn followup-chip" data-q="How much memory does ${escapeHtml(topName)} need?">Ask LLM: Memory of ${escapeHtml(topName)}?</button>`;

    return `
      <div class="evidence-section">
        ${methodCards ? `<div class="evidence-heading">Structured Benchmark Evidence (Top Recommended Methods)</div><div class="method-cards-grid">${methodCards}</div>` : ""}
        <div class="evidence-heading">Matched Benchmark Datasets</div>
        <table class="matched-ds-table">
          <thead><tr><th>ID</th><th>Technology</th><th>Context</th><th>Sim.</th><th>Dataset Top-3</th></tr></thead>
          <tbody>${dsRows}</tbody>
        </table>
        <div class="followup-suggestions">
          ${followBtnMem}
          <button class="pill-btn followup-chip" data-q="Can ${escapeHtml(topName)} run on RTX 5000?">Ask LLM: GPU for ${escapeHtml(topName)}?</button>
          <button class="pill-btn followup-chip" data-q="Compare the top recommended methods and their trade-offs">Ask LLM: Compare trade-offs</button>
        </div>
      </div>
    `;
  }

  function appendMessage(role, markdownText, result = null, responseMode = "recommendation", warning = null, needApiCta = false) {
    const row = document.createElement("div");
    row.className = `msg-row ${role}`;
    const roleLabel = document.createElement("div");
    roleLabel.className = "msg-role";
    roleLabel.textContent = role === "user" ? "You" : "SOI_Bench Agent";
    const bubble = document.createElement("div");
    bubble.className = "msg-bubble";

    let inner = "";
    if (warning) inner += `<div class="toast-warn">${escapeHtml(warning)}</div>`;
    inner += renderMarkdown(markdownText);
    if (needApiCta) {
      const btnLabel =
        apiState === "untested" ? "Test & Connect API Now" : "Configure & Test API Connection";
      inner += `<div class="connect-api-cta"><button type="button" class="btn-connect-inline">${escapeHtml(btnLabel)}</button></div>`;
    }
    if (role === "assistant" && result && responseMode !== "follow_up_qa") {
      inner += renderEvidenceCards(result);
    }
    bubble.innerHTML = inner;

    bubble.querySelectorAll(".followup-chip").forEach((btn) => {
      btn.addEventListener("click", () => submitUserQuery(btn.getAttribute("data-q")));
    });
    bubble.querySelectorAll(".btn-connect-inline").forEach((btn) => {
      btn.addEventListener("click", () => {
        openApiSettings();
        if (apiState === "untested" && els.apiKey.value.trim()) {
          handleTestAndConnect();
        }
      });
    });

    row.appendChild(roleLabel);
    row.appendChild(bubble);
    els.stream.appendChild(row);
    els.stream.scrollTop = els.stream.scrollHeight;
  }

  function buildUnconnectedNotice() {
    if (apiState === "untested") {
      return [
        "## API Not Yet Tested & Connected",
        "You entered or modified API settings above, but the connection has not been verified yet.",
        '- Click **Test & Connect API** in the top settings bar (or the button below) to verify your **API Key**, **Model**, and **API Base URL**, then send your message again.',
        "- Or use the **right-hand Dataset Profile panel** for offline benchmark lookup without an API.",
      ].join("\n");
    }
    if (apiState === "failed") {
      return [
        "## API Connection Not Active",
        `Your last API connection test failed (\`${lastApiMessage || "unverified endpoint"}\`).`,
        "- Please fix your **API Key**, **Model**, or **API Base URL** above and click **Test & Connect API** before sending free-text messages.",
        "- Or use the **right-hand Dataset Profile panel** for offline benchmark lookup.",
      ].join("\n");
    }
    if (apiState === "testing") {
      return [
        "## API Connection Test in Progress",
        "Please wait for the ongoing API connection test above to complete before sending a free-text message.",
      ].join("\n");
    }
    return [
      "## API Connection Required for Free-Text Chat",
      "Free-text messages require a verified LLM API connection.",
      "- **To ask free-text questions**: select a **Provider** (e.g., `OpenAI` or `DeepSeek`) in the top bar, enter your **API Key**, **Model**, and **API Base URL**, and click **Test & Connect API**.",
      "- **Without connecting an API**: select your dataset parameters in the **right-hand Dataset Profile panel** and click **Run Benchmark Match** (or click a preset benchmark scenario above).",
    ].join("\n");
  }

  async function submitUserQuery(rawText) {
    const text = String(rawText || "").trim();
    if (!text) return;

    if (text === "/reset") {
      agent.reset();
      syncSidebarFromProfile();
      els.stream.innerHTML = "";
      appendWelcome();
      return;
    }

    appendMessage("user", text);
    els.input.value = "";

    if (!isApiConnected()) {
      openApiSettings();
      appendMessage("assistant", buildUnconnectedNotice(), null, "api_required", null, apiState !== "testing");
      return;
    }

    els.sendBtn.disabled = true;
    els.sendBtn.textContent = "Thinking...";

    try {
      const out = await agent.respond(text, verifiedApiConfig);
      if (out.responseMode === "api_error") {
        apiState = "failed";
        verifiedApiConfig = null;
        lastApiMessage = "Request failed during chat; please re-test your API settings.";
        renderApiStatusUI();
      }
      syncSidebarFromProfile();
      appendMessage("assistant", out.text, out.result, out.responseMode, agent.lastWarning, out.needApiCta);
    } finally {
      els.sendBtn.disabled = false;
      els.sendBtn.textContent = "Ask Agent";
    }
  }

  function executePanelLookup(customQueryText = null) {
    const summaryStr = agent.formatProfileSummary(agent.profile);
    if (isApiConnected()) {
      const q = customQueryText || `Recommend spatial omics integration methods for dataset profile: ${summaryStr}.`;
      submitUserQuery(q);
      return;
    }
    appendMessage("user", `Panel Benchmark Lookup: ${summaryStr}`);
    const out = agent.runPanelLookup(agent.profile);
    appendMessage("assistant", out.text, out.result, out.responseMode, null, out.needApiCta);
  }

  function appendWelcome() {
    appendMessage(
      "assistant",
      "Welcome to **SOI_Bench Recommendation Agent**.\n\n- **To chat in natural language**: Select a **Provider** (`OpenAI`, `DeepSeek`, etc.) in the top bar, enter your **API Key**, **Model**, and **API Base URL**, and click **Test & Connect API**. Free-text chat unlocks once the connection test turns green.\n- **Without connecting an API**: Use the **right-hand Dataset Profile panel** and click **Run Benchmark Match** (or click a preset benchmark scenario above) for exact benchmark lookups."
    );
  }

  els.sendBtn.addEventListener("click", () => submitUserQuery(els.input.value));
  els.input.addEventListener("keydown", (e) => {
    if (e.key === "Enter" && !e.shiftKey) {
      e.preventDefault();
      submitUserQuery(els.input.value);
    }
  });

  els.resetBtn.addEventListener("click", () => submitUserQuery("/reset"));

  document.querySelectorAll(".example-query-btn").forEach((btn) => {
    btn.addEventListener("click", () => {
      agent.reset();
      const rawProf = btn.getAttribute("data-profile");
      if (rawProf) {
        try {
          Object.assign(agent.profile, JSON.parse(rawProf));
        } catch (_) {}
      }
      syncSidebarFromProfile();
      executePanelLookup(btn.getAttribute("data-query"));
    });
  });

  els.applyProfileBtn.addEventListener("click", () => {
    readProfileFromSidebar();
    executePanelLookup();
  });

  renderApiStatusUI();
  appendWelcome();
}

if (typeof window !== "undefined" && window.document) {
  window.addEventListener("DOMContentLoaded", initBrowserUI);
}

if (typeof module !== "undefined" && module.exports) {
  module.exports = { ProfileParser, Recommender, WebConversationAgent, createEmptyProfile };
}
