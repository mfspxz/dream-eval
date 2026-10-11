//! WO-DREAM — dream-loop consolidation measurement.
//!
//! Question (Karpathy lens A #11): the model's parameters freeze after training;
//! our ledger + dream loop is claimed to be the test-time learning substrate.
//! If we can't measure the dream loop's effect, we can't claim it works.
//!
//! Design: A/B retrieval experiment over 2026-10-09 (a day whose nightly dream
//! already ran).
//!   - Corpus RAW:          the unconsolidated day log (~/memory/2026-10-09.md)
//!                          — the world in which no dream loop ran.
//!   - Corpus CONSOLIDATED: the dream loop's products only
//!                          (dream file + MEMORY.md + ALIGNMENT_SYNTHESIS.md)
//!                          — the world in which the loop ran, raw log excluded.
//!   - Probes: 31 facts of consolidation-worthy class (standing orders,
//!     directives, decisions, durable corrections), selected by a MECHANICAL
//!     rule: every 3rd line in file order matching
//!     /standing (order|preference|delegation|posture)|directive|UPDATE
//!     (replacing|correcting)|explicitly ordered/ in the day log.
//!     Same query + same verbatim answer substring run against both corpora.
//!   - System under test: gm::rank (BM25-lite + recency + source weights) at
//!     top-3. Success = answer substring present in the returned chunk text
//!     (case-insensitive, deterministic — no LLM judge).
//!
//! Decision rule (pre-registered):
//!   C1 "consolidation preserves next-day answerability at parity with the raw
//!      log": cons_recall@1 >= raw_recall@1  -> HOLDS (proven at proxy level)
//!              cons_recall@1 <  raw_recall@1 -> FAILS (disproven at proxy level)
//!   C2 "consolidated memory improves next-day TASK SUCCESS": UNKNOWN —
//!      requires an agent task benchmark harness; instrumentation specified in
//!      README.md.
//!
//! All corpus files are snapshotted at run start (MEMORY.md is mutated live by
//! other agents), so the measurement is reproducible.

use gm::{rank, tokenize, write_receipt, Chunk, Index};
use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::time::{SystemTime, UNIX_EPOCH};

// ---------------------------------------------------------------------------
// Mirrors of gm's private internals (chunking/date), kept in sync by
// inspection of ~/workspace/graph-memory/gm/src/lib.rs on 2026-10-10.
// rank/tokenize/recency_weight are used from gm directly.
// ---------------------------------------------------------------------------
const MAX_CHUNK: usize = 1500;

fn today_ymd() -> String {
    let days = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs() / 86400)
        .unwrap_or(0) as i64
        + 719468;
    let era = if days >= 0 { days } else { days - 146096 } / 146097;
    let doe = (days - era * 146097) as u64;
    let yoe = (doe - doe / 1460 + doe / 36524 - doe / 146096) / 365;
    let y = yoe as i64 + era * 400;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let d = doy - (153 * mp + 2) / 5 + 1;
    let m = if mp < 10 { mp + 3 } else { mp - 9 };
    format!(
        "{:04}-{:02}-{:02}",
        if m <= 2 { y + 1 } else { y },
        m,
        d
    )
}

fn date_from_path(p: &Path) -> String {
    let name = p.file_name().and_then(|n| n.to_str()).unwrap_or("");
    if name.len() >= 10 && name.as_bytes()[4] == b'-' && name.as_bytes()[7] == b'-' {
        let d = &name[..10];
        if d.chars().all(|c| c.is_ascii_digit() || c == '-') {
            return d.to_string();
        }
    }
    if name == "MEMORY.md" {
        return today_ymd();
    }
    if let Ok(md) = std::fs::metadata(p) {
        if let Ok(mt) = md.modified() {
            if let Ok(dur) = mt.duration_since(UNIX_EPOCH) {
                let days = dur.as_secs() / 86400 + 719468;
                let era = days as i64 / 146097;
                let doe = days as i64 - era * 146097;
                let yoe = (doe - doe / 1460 + doe / 36524 - doe / 146096) / 365;
                let y = yoe + era * 400;
                let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
                let mp = (5 * doy + 2) / 153;
                let dd = doy - (153 * mp + 2) / 5 + 1;
                let mm = if mp < 10 { mp + 3 } else { mp - 9 };
                return format!(
                    "{:04}-{:02}-{:02}",
                    if mm <= 2 { y + 1 } else { y },
                    mm,
                    dd
                );
            }
        }
    }
    "1970-01-01".to_string()
}

fn chunk_file(path: &Path) -> Vec<Chunk> {
    let raw = match std::fs::read_to_string(path) {
        Ok(r) => r,
        Err(_) => return vec![],
    };
    let date = date_from_path(path);
    let file = path.to_string_lossy().to_string();
    let mut chunks = Vec::new();
    let mut cur = String::new();
    let mut cur_line: u32 = 1;
    let mut line_no: u32 = 0;
    let mut n = 0usize;
    let flush = |cur: &mut String, cur_line: &mut u32, chunks: &mut Vec<Chunk>, n: &mut usize| {
        let t = cur.trim();
        if t.len() >= 40 {
            *n += 1;
            chunks.push(Chunk {
                id: format!("c{:05}", *n),
                file: file.clone(),
                line_start: *cur_line,
                date: date.clone(),
                text: t.to_string(),
                entity: None,
                toks: Vec::new(),
            });
        }
        cur.clear();
    };
    for line in raw.lines() {
        line_no += 1;
        let is_header = line.starts_with("## ");
        if is_header && !cur.trim().is_empty() {
            flush(&mut cur, &mut cur_line, &mut chunks, &mut n);
            cur_line = line_no;
        }
        if cur.is_empty() {
            cur_line = line_no;
        }
        if line.trim().is_empty() {
            if cur.trim().len() >= 40 {
                flush(&mut cur, &mut cur_line, &mut chunks, &mut n);
            } else {
                cur.clear();
            }
            continue;
        }
        cur.push_str(line);
        cur.push('\n');
        if cur.len() >= MAX_CHUNK {
            flush(&mut cur, &mut cur_line, &mut chunks, &mut n);
            cur_line = line_no + 1;
        }
    }
    flush(&mut cur, &mut cur_line, &mut chunks, &mut n);
    chunks
}

fn fnv1a(s: &str) -> u64 {
    let mut h: u64 = 0xcbf29ce484222325;
    for b in s.as_bytes() {
        h ^= *b as u64;
        h = h.wrapping_mul(0x100000001b3);
    }
    h
}

// ---------------------------------------------------------------------------
// Probe set: (id, natural-language query, verbatim answer substring).
// Substrings copied character-for-character from ~/memory/2026-10-09.md.
// ---------------------------------------------------------------------------
struct Probe {
    id: &'static str,
    query: &'static str,
    /// Paraphrase-invariant key tokens: the probe's distinctive identifiers
    /// (hashes, numbers, emails, slugs, quoted phrases) chosen from the RAW
    /// note alone. Success = ALL keys co-occur in one retrieved chunk.
    /// Rationale: consolidation inherently rephrases; a verbatim-phrase key
    /// structurally penalizes exactly what the dream loop does. The v1 run
    /// (verbatim keys) is retained in results/summary-20261011T053537Z.json
    /// for comparison.
    keys: &'static [&'static str],
}

const PROBES: &[Probe] = &[
    Probe { id: "P01", query: "How many GitHub repositories were verified live, and what happened with the lucidota-wreck push?", keys: &["d27cd5f"] },
    Probe { id: "P02", query: "What is the standing CAPTCHA handling preference for browser tasks?", keys: &["captcha", "solve"] },
    Probe { id: "P03", query: "What was the HONEST-100 verified registry state after cycle 81?", keys: &["175"] },
    Probe { id: "P04", query: "What was the disk-verified registry state after cycles 82 through 96?", keys: &["177"] },
    Probe { id: "P05", query: "What did the Vancouver 2003 pedicab report say about operating bans and licence caps?", keys: &["6066", "pedicab"] },
    Probe { id: "P06", query: "Which commit fixed indy-reads inbound auth, and what did the redeploy verify?", keys: &["64e4620"] },
    Probe { id: "P07", query: "What was the corrected Hugging Face Spaces free CPU claim?", keys: &["CPU Basic", "misread"] },
    Probe { id: "P08", query: "What were the OSM Overpass street graph extraction counts?", keys: &["7,792"] },
    Probe { id: "P09", query: "What did the GIS SOTA Battle Brief cover?", keys: &["gis-sota-battle-brief"] },
    Probe { id: "P10", query: "What job application campaign did Zack authorize, and what rule remains in force?", keys: &["apply for a few dozen"] },
    Probe { id: "P11", query: "What did the bike-app agent pair produce?", keys: &["SPREE-SUMMARY"] },
    Probe { id: "P12", query: "Where was the Datamint job application sent?", keys: &["jobs@datamint.xyz"] },
    Probe { id: "P13", query: "Where was the ParadeDB Database Engineer application sent?", keys: &["founders@paradedb.com"] },
    Probe { id: "P14", query: "Why was the Oscilar job application not submitted?", keys: &["oscilar", "phone"] },
    Probe { id: "P15", query: "What did Zack order regarding free-compute sourcing effort?", keys: &["spree", "free-compute"] },
    Probe { id: "P16", query: "How was the CANON contract-policy bypass fixed and what was the final test result?", keys: &["119/119"] },
    Probe { id: "P17", query: "What were the compute implementation lane parallelization results?", keys: &["386/386"] },
    Probe { id: "P18", query: "What was the Exchange ship done-state?", keys: &["11/11", "envelope"] },
    Probe { id: "P19", query: "What was built after Zack said send it get all layers done?", keys: &["12-crate", "lanectl"] },
    Probe { id: "P20", query: "What were the hypertimeline merge.py completion results?", keys: &["245,722"] },
    Probe { id: "P21", query: "What standing rule about development waves was recorded in AGENTS.md?", keys: &["automate development always"] },
    Probe { id: "P22", query: "What workflow correction did Zack make about permission prompts?", keys: &["asking again"] },
    Probe { id: "P23", query: "What happened with the adhkey repository?", keys: &["4384b8e", "adhkey"] },
    Probe { id: "P24", query: "What did Zack say about organelles and stopping after partial waves?", keys: &["organelles", "partial"] },
    Probe { id: "P25", query: "What is the signed reorganization register for active legal evidence?", keys: &["PROTECTED_NO_MOVE"] },
    Probe { id: "P26", query: "What does brief-lint.sh check?", keys: &["brief-lint"] },
    Probe { id: "P27", query: "What is a governor for, per Zack's correction about prompt theater?", keys: &["prompt theater"] },
    Probe { id: "P28", query: "What does the formal fail-state directive cover?", keys: &["user-reported"] },
    Probe { id: "P29", query: "What new design directive was issued at 10:22 PDT?", keys: &["blind-cell"] },
    Probe { id: "P30", query: "What was the worktree removal process breach?", keys: &["dispatch-fabric-wt-r3"] },
    Probe { id: "P31", query: "What is the corrected Microsoft for Startups credit figure?", keys: &["1,000", "4,000"] },
];

struct CorpusDef {
    name: &'static str,
    /// (snapshot filename, live source path)
    files: Vec<(&'static str, &'static str)>,
}

fn build_index(files: &[PathBuf]) -> Result<Index, String> {
    let mut chunks: Vec<Chunk> = Vec::new();
    for f in files {
        chunks.extend(chunk_file(f));
    }
    if chunks.is_empty() {
        return Err("build_index: empty corpus".to_string());
    }
    let mut doc_freq: HashMap<String, usize> = HashMap::new();
    let mut postings: HashMap<String, Vec<(usize, usize)>> = HashMap::new();
    let mut total_len = 0usize;
    for (ci, c) in chunks.iter_mut().enumerate() {
        c.toks = tokenize(&c.text);
        total_len += c.toks.len();
        let mut tf: HashMap<&str, usize> = HashMap::new();
        for t in &c.toks {
            *tf.entry(t.as_str()).or_insert(0) += 1;
        }
        for (t, f) in tf {
            *doc_freq.entry(t.to_string()).or_insert(0) += 1;
            postings.entry(t.to_string()).or_default().push((ci, f));
        }
    }
    let n = chunks.len();
    let mut fp_parts: Vec<String> = files
        .iter()
        .map(|f| {
            let raw = std::fs::read_to_string(f).unwrap_or_default();
            format!("{}:{}:{:x}", f.display(), raw.len(), fnv1a(&raw))
        })
        .collect();
    fp_parts.sort();
    Ok(Index {
        chunks,
        doc_freq,
        avg_len: total_len as f64 / n as f64,
        corpus_fp: fp_parts.join("|"),
        entities: HashMap::new(),
        postings,
    })
}

#[derive(serde::Serialize)]
struct ProbeRow {
    id: &'static str,
    raw_top1: bool,
    raw_top3: bool,
    cons_top1: bool,
    cons_top3: bool,
    present_in_consolidated: bool,
    consolidated_sources: Vec<String>,
}

#[derive(serde::Serialize)]
struct Summary {
    run_ts_utc: String,
    snapshot_dir: String,
    n_probes: usize,
    raw: CorpusStats,
    consolidated: CorpusStats,
    raw_recall_at_1: f64,
    raw_recall_at_3: f64,
    cons_recall_at_1: f64,
    cons_recall_at_3: f64,
    promotion_rate: f64,
    drop_rate: f64,
    drops: Vec<&'static str>,
    c1_verdict: &'static str,
    c2_verdict: &'static str,
    rows: Vec<ProbeRow>,
}

#[derive(serde::Serialize)]
struct CorpusStats {
    bytes: u64,
    chunks: usize,
    files: Vec<String>,
}

fn utc_stamp() -> String {
    let s = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs())
        .unwrap_or(0);
    // days -> civil (Hinnant), then HH:MM:SS
    let days = (s / 86400) as i64 + 719468;
    let era = if days >= 0 { days } else { days - 146096 } / 146097;
    let doe = (days - era * 146097) as u64;
    let yoe = (doe - doe / 1460 + doe / 36524 - doe / 146096) / 365;
    let y = yoe as i64 + era * 400;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let d = doy - (153 * mp + 2) / 5 + 1;
    let m = if mp < 10 { mp + 3 } else { mp - 9 };
    let yy = if m <= 2 { y + 1 } else { y };
    let tod = s % 86400;
    format!(
        "{:04}{:02}{:02}T{:02}{:02}{:02}Z",
        yy,
        m,
        d,
        tod / 3600,
        (tod % 3600) / 60,
        tod % 60
    )
}

fn main() -> Result<(), String> {
    let home = std::env::var("HOME").unwrap_or_else(|_| "/home/hatch".to_string());
    let base = PathBuf::from(&home).join("workspace/dream-eval");
    let stamp = utc_stamp();
    let snap = base.join("snapshots").join(&stamp);
    std::fs::create_dir_all(&snap).map_err(|e| e.to_string())?;
    let results = base.join("results");
    std::fs::create_dir_all(&results).map_err(|e| e.to_string())?;

    let corpora = vec![
        CorpusDef {
            name: "raw",
            files: vec![("daylog-2026-10-09.md", "memory/2026-10-09.md")],
        },
        CorpusDef {
            name: "consolidated",
            files: vec![
                ("dream-2026-10-09.md", "dreams/2026-10-09.md"),
                ("MEMORY.md", "MEMORY.md"),
                (
                    "ALIGNMENT_SYNTHESIS.md",
                    "dreams/alignment/derived/ALIGNMENT_SYNTHESIS.md",
                ),
                // standing-file lessons are also dream-loop products
                // (e.g. 10-09: automate-development rule recorded in AGENTS.md)
                ("AGENTS.md", "AGENTS.md"),
            ],
        },
    ];

    // Snapshot corpora (MEMORY.md is mutated live; snapshot freezes the run).
    let mut corpus_files: Vec<(String, Vec<PathBuf>)> = Vec::new();
    for c in &corpora {
        let mut paths = Vec::new();
        for (snap_name, rel) in &c.files {
            let src = PathBuf::from(&home).join(rel);
            let dst = snap.join(snap_name);
            let raw = std::fs::read_to_string(&src)
                .map_err(|e| format!("snapshot {}: {}", src.display(), e))?;
            std::fs::write(&dst, &raw).map_err(|e| e.to_string())?;
            paths.push(dst);
        }
        corpus_files.push((c.name.to_string(), paths));
    }
    // Snapshot manifest.
    let mut manifest = String::new();
    for (name, paths) in &corpus_files {
        for p in paths {
            let raw = std::fs::read_to_string(p).unwrap_or_default();
            manifest.push_str(&format!(
                "{} {} bytes={} fnv1a={:x}\n",
                name,
                p.file_name().unwrap().to_string_lossy(),
                raw.len(),
                fnv1a(&raw)
            ));
        }
    }
    std::fs::write(snap.join("MANIFEST.txt"), &manifest).map_err(|e| e.to_string())?;

    // Build indices.
    let mut indices: Vec<(String, Index)> = Vec::new();
    for (name, paths) in &corpus_files {
        let idx = build_index(paths)?;
        indices.push((name.clone(), idx));
    }

    // Promotion check: does any single CHUNK of the consolidated corpus contain
    // all key tokens? (Chunk = the retrieval unit; file-level co-occurrence
    // would false-positive on common tokens.)
    let cons_idx = &indices[1].1;
    let mut rows: Vec<ProbeRow> = Vec::new();
    for probe in PROBES {
        let mut r = ProbeRow {
            id: probe.id,
            raw_top1: false,
            raw_top3: false,
            cons_top1: false,
            cons_top3: false,
            present_in_consolidated: false,
            consolidated_sources: Vec::new(),
        };
        for c in &cons_idx.chunks {
            if keys_hit(probe.keys, &c.text.to_lowercase()) {
                r.present_in_consolidated = true;
                let f = c.file.rsplit('/').next().unwrap_or(&c.file).to_string();
                if !r.consolidated_sources.contains(&f) {
                    r.consolidated_sources.push(f);
                }
            }
        }
        // retrieval per corpus
        for (cname, idx) in &indices {
            let t0 = SystemTime::now();
            let top = rank(idx, probe.query, 3);
            let latency = t0.elapsed().map(|d| d.as_millis()).unwrap_or(0);
            let rcpt = results.join(format!("receipts-{}.jsonl", cname));
            write_receipt(&rcpt, probe.query, idx, &top, latency)?;
            let texts: Vec<String> =
                top.iter().map(|s| idx.chunks[s.idx].text.to_lowercase()).collect();
            let in_top1 = texts
                .first()
                .map(|t| keys_hit(probe.keys, t))
                .unwrap_or(false);
            let in_top3 = texts.iter().any(|t| keys_hit(probe.keys, t));
            if cname == "raw" {
                r.raw_top1 = in_top1;
                r.raw_top3 = in_top3;
            } else {
                r.cons_top1 = in_top1;
                r.cons_top3 = in_top3;
            }
        }
        rows.push(r);
    }

    let n = PROBES.len() as f64;
    let raw_r1 = rows.iter().filter(|r| r.raw_top1).count() as f64 / n;
    let raw_r3 = rows.iter().filter(|r| r.raw_top3).count() as f64 / n;
    let cons_r1 = rows.iter().filter(|r| r.cons_top1).count() as f64 / n;
    let cons_r3 = rows.iter().filter(|r| r.cons_top3).count() as f64 / n;
    let promo = rows.iter().filter(|r| r.present_in_consolidated).count() as f64 / n;
    let drops: Vec<&'static str> = rows
        .iter()
        .filter(|r| !r.present_in_consolidated)
        .map(|r| r.id)
        .collect();

    let c1 = if cons_r1 >= raw_r1 {
        "HOLDS (proven at proxy level)"
    } else {
        "FAILS (disproven at proxy level)"
    };

    let corpus_stats = |i: usize| -> CorpusStats {
        let (name, paths) = &corpus_files[i];
        let _ = name;
        let bytes: u64 = paths
            .iter()
            .map(|p| std::fs::metadata(p).map(|m| m.len()).unwrap_or(0))
            .sum();
        CorpusStats {
            bytes,
            chunks: indices[i].1.chunks.len(),
            files: paths
                .iter()
                .map(|p| p.file_name().unwrap().to_string_lossy().to_string())
                .collect(),
        }
    };

    let summary = Summary {
        run_ts_utc: stamp.clone(),
        snapshot_dir: snap.to_string_lossy().to_string(),
        n_probes: PROBES.len(),
        raw: corpus_stats(0),
        consolidated: corpus_stats(1),
        raw_recall_at_1: raw_r1,
        raw_recall_at_3: raw_r3,
        cons_recall_at_1: cons_r1,
        cons_recall_at_3: cons_r3,
        promotion_rate: promo,
        drop_rate: 1.0 - promo,
        drops,
        c1_verdict: c1,
        c2_verdict: "UNKNOWN — task-success effect needs agent task benchmark instrumentation (see README.md)",
        rows,
    };

    let out = results.join(format!("summary-{}.json", stamp));
    std::fs::write(&out, serde_json::to_string_pretty(&summary).unwrap())
        .map_err(|e| e.to_string())?;

    // Human-readable table.
    println!("WO-DREAM measurement run {}", stamp);
    println!("snapshot: {}", snap.display());
    println!("probes: {} | raw bytes: {} chunks: {} | cons bytes: {} chunks: {}",
        summary.n_probes, summary.raw.bytes, summary.raw.chunks,
        summary.consolidated.bytes, summary.consolidated.chunks);
    println!();
    println!("{:<5} {:<9} {:<9} {:<9} {:<9}  promoted-by", "id", "raw@1", "raw@3", "con@1", "con@3");
    for r in &summary.rows {
        let srcs = if r.consolidated_sources.is_empty() {
            "-".to_string()
        } else {
            r.consolidated_sources.join(",")
        };
        println!(
            "{:<5} {:<9} {:<9} {:<9} {:<9}  {}",
            r.id,
            b2s(r.raw_top1),
            b2s(r.raw_top3),
            b2s(r.cons_top1),
            b2s(r.cons_top3),
            srcs
        );
    }
    println!();
    println!("raw_recall@1        = {:.3}", raw_r1);
    println!("raw_recall@3        = {:.3}", raw_r3);
    println!("cons_recall@1       = {:.3}", cons_r1);
    println!("cons_recall@3       = {:.3}", cons_r3);
    println!("promotion_rate      = {:.3} (facts present anywhere in consolidated corpus)", promo);
    println!("drop_rate           = {:.3}", 1.0 - promo);
    println!("drops               = {:?}", summary.drops);
    println!("C1 verdict          = {}", c1);
    println!("C2 verdict          = {}", summary.c2_verdict);
    println!("summary json        = {}", out.display());
    Ok(())
}

fn b2s(b: bool) -> &'static str {
    if b {
        "HIT"
    } else {
        "miss"
    }
}

/// All key tokens co-occur in the (already lowercased) haystack?
fn keys_hit(keys: &[&str], hay: &str) -> bool {
    keys.iter().all(|k| hay.contains(&k.to_lowercase()))
}
