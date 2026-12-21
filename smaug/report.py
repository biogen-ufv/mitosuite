"""Self-contained interactive HTML report generator for SMAUG (zero external dependencies)."""

from __future__ import annotations

import html
import json
import re
from typing import Optional

from .context import summarize_by_host_gene
from .models import AnalysisResult
from .parsers import clean_species_name, format_genome_header_label, is_organism_derived_id, preferred_genome_stem
from .visualizer import CONTEXT_COLORS, render_circular_svg, render_host_genes_svg


def _safe_stem(name: str) -> str:
    """File-name stem safe to embed in attributes, inline JS and download names."""
    return re.sub(r"[^A-Za-z0-9._-]+", "_", str(name)).strip("._-")[:120] or "smaug"


def _esc(val: object) -> str:
    return html.escape(str(val), quote=True)


def render_html_report(
    result: AnalysisResult,
    *,
    circular_svg: Optional[str] = None,
    host_svg: Optional[str] = None,
) -> str:
    """Build a single-file interactive HTML report with SVG + 300-DPI PNG export buttons."""
    circ_svg = circular_svg or render_circular_svg(result)
    h_svg = host_svg or render_host_genes_svg(result)
    genome = result.genome
    orfs = result.orfs

    grouped = summarize_by_host_gene(orfs)
    host_names = sorted(grouped.keys(), key=lambda k: (-len(grouped[k]), k))
    host_options = "\n".join(
        f'<option value="{_esc(h)}">{_esc(h)} ({len(grouped[h])})</option>' for h in host_names
    )
    context_options = "\n".join(
        f'<option value="{_esc(k)}">{_esc(lbl)}</option>'
        for k, (_, lbl) in CONTEXT_COLORS.items()
    )

    # Host-gene distribution bars
    max_host = max((len(v) for v in grouped.values()), default=1)
    host_bars_html = []
    for hname in host_names[:14]:
        cnt = len(grouped[hname])
        pct = (cnt / max_host) * 100.0
        host_bars_html.append(
            f"""<div class="bar-row" data-host="{_esc(hname)}">
              <div class="bar-label" title="{_esc(hname)}">{_esc(hname)}</div>
              <div class="bar-track"><div class="bar-fill" style="width:{pct:.1f}%"></div></div>
              <div class="bar-val">{cnt}</div>
            </div>"""
        )
    if not host_bars_html:
        host_bars_html.append('<p class="muted">No hidden ORFs detected.</p>')

    # Safe JSON payload for interactive table, search, and detail drawer
    orfs_json = json.dumps([o.to_dict() for o in orfs], ensure_ascii=False).replace("</", "<\\/").replace("<!--", "<\\u0021--")
    stem = _safe_stem(preferred_genome_stem(genome))

    inside_gene_count = sum(1 for o in orfs if o.primary_host_gene is not None)
    mdp_count = sum(1 for o in orfs if o.known_mdp_match)
    blast_hit_count = sum(1 for o in orfs if o.blast_hits)

    warnings_html = ""
    if result.warnings:
        items = "".join(f"<li>{_esc(w)}</li>" for w in result.warnings)
        warnings_html = f'<div class="alert-warn"><strong>Analysis Notes:</strong><ul>{items}</ul></div>'

    header_label = format_genome_header_label(genome)
    primary_name = clean_species_name(genome.organism or genome.name) or genome.name
    raw_acc = (genome.accession or genome.record_id or "").strip()
    show_acc = bool(raw_acc) and not is_organism_derived_id(raw_acc, primary_name)
    name_html = f"<strong><em>{_esc(primary_name)}</em></strong>" if genome.organism else f"<strong>{_esc(primary_name)}</strong>"
    acc_html = f" ({_esc(raw_acc)})" if show_acc else ""

    return f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8"/>
<meta name="viewport" content="width=device-width, initial-scale=1.0"/>
<title>SMAUG Report — {_esc(header_label)}</title>
<style>
  :root {{
    --bg: #F8FAFC;
    --card: #FFFFFF;
    --border: #E2E8F0;
    --text: #0F172A;
    --muted: #64748B;
    --accent: #DB2777;
    --accent2: #2563EB;
    --ok: #059669;
    --warn: #D97706;
  }}
  * {{ box-sizing: border-box; }}
  body {{
    margin: 0; padding: 0;
    background: var(--bg); color: var(--text);
    font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, Helvetica, Arial, sans-serif;
    line-height: 1.5;
  }}
  header {{
    background: linear-gradient(135deg, #0F172A 0%, #1E293B 60%, #312E81 100%);
    color: #FFFFFF; padding: 28px 36px;
    border-bottom: 4px solid var(--accent);
  }}
  header h1 {{ margin: 0 0 6px 0; font-size: 26px; letter-spacing: -0.02em; }}
  header .sub {{ color: #CBD5E1; font-size: 13.5px; }}
  .container {{ max-width: 1320px; margin: 0 auto; padding: 24px 28px 60px; }}
  .kpi-grid {{
    display: grid; grid-template-columns: repeat(auto-fit, minmax(175px, 1fr));
    gap: 14px; margin-bottom: 22px;
  }}
  .kpi {{
    background: var(--card); border: 1px solid var(--border); border-radius: 12px;
    padding: 16px 18px; box-shadow: 0 1px 2px rgba(15,23,42,0.04);
  }}
  .kpi .lbl {{ font-size: 11.5px; text-transform: uppercase; letter-spacing: 0.05em; color: var(--muted); font-weight: 700; }}
  .kpi .val {{ font-size: 24px; font-weight: 800; margin-top: 4px; color: var(--text); }}
  .kpi .hint {{ font-size: 11.5px; color: var(--muted); margin-top: 2px; }}
  .kpi.accent .val {{ color: var(--accent); }}
  .kpi.ok .val {{ color: var(--ok); }}
  .card {{
    background: var(--card); border: 1px solid var(--border); border-radius: 12px;
    padding: 20px 22px; margin-bottom: 22px; box-shadow: 0 1px 3px rgba(15,23,42,0.04);
  }}
  .card-head {{
    display: flex; flex-wrap: wrap; align-items: center; justify-content: space-between;
    gap: 12px; margin-bottom: 14px; border-bottom: 1px solid var(--border); padding-bottom: 12px;
  }}
  .card-head h2 {{ margin: 0; font-size: 17px; }}
  .btn-group {{ display: flex; gap: 8px; flex-wrap: wrap; }}
  button, .btn {{
    background: #0F172A; color: #FFFFFF; border: none; border-radius: 7px;
    padding: 7px 13px; font-size: 12.5px; font-weight: 600; cursor: pointer;
    transition: background 0.15s ease;
  }}
  button:hover {{ background: #334155; }}
  button.primary {{ background: var(--accent); }}
  button.primary:hover {{ background: #BE185D; }}
  button.secondary {{ background: #F1F5F9; color: #0F172A; border: 1px solid #CBD5E1; }}
  button.secondary:hover {{ background: #E2E8F0; }}
  .svg-wrap {{
    width: 100%; overflow-x: auto; text-align: center;
    border: 1px solid #F1F5F9; border-radius: 8px; padding: 8px; background: #FFFFFF;
  }}
  .svg-wrap svg {{ max-width: 100%; height: auto; }}
  .tabs {{ display: flex; gap: 6px; margin-bottom: 16px; border-bottom: 2px solid var(--border); }}
  .tab-btn {{
    background: transparent; color: var(--muted); border-radius: 8px 8px 0 0;
    padding: 10px 18px; font-size: 13.5px; font-weight: 700;
  }}
  .tab-btn.active {{ background: var(--card); color: var(--accent); border: 1px solid var(--border); border-bottom: 2px solid #FFFFFF; margin-bottom: -2px; }}
  .tab-pane {{ display: none; }}
  .tab-pane.active {{ display: block; }}
  .filters {{
    display: flex; flex-wrap: wrap; gap: 10px; margin-bottom: 14px; align-items: center;
  }}
  .filters input, .filters select {{
    padding: 7px 11px; border: 1px solid #CBD5E1; border-radius: 7px; font-size: 13px;
    background: #FFFFFF; color: var(--text);
  }}
  .table-wrap {{ width: 100%; overflow-x: auto; }}
  table {{ width: 100%; border-collapse: collapse; font-size: 12.5px; }}
  th, td {{ text-align: left; padding: 9px 10px; border-bottom: 1px solid var(--border); }}
  th {{ background: #F8FAFC; font-weight: 700; color: #334155; position: sticky; top: 0; cursor: pointer; user-select: none; }}
  tr:hover td {{ background: #F8FAFC; }}
  .badge {{
    display: inline-block; padding: 2px 7px; border-radius: 999px;
    font-size: 11px; font-weight: 700; white-space: nowrap;
  }}
  .badge-host {{ background: #EFF6FF; color: #1D4ED8; border: 1px solid #BFDBFE; }}
  .badge-mdp {{ background: #FEF3C7; color: #92400E; border: 1px solid #FDE68A; }}
  .badge-blast {{ background: #D1FAE5; color: #065F46; border: 1px solid #A7F3D0; }}
  .badge-ctx {{ color: #FFFFFF; }}
  .bar-row {{
    display: grid; grid-template-columns: 140px 1fr 48px; gap: 10px;
    align-items: center; margin-bottom: 7px; cursor: pointer;
  }}
  .bar-row:hover .bar-label {{ color: var(--accent); }}
  .bar-label {{ font-size: 12.5px; font-weight: 600; overflow: hidden; text-overflow: ellipsis; white-space: nowrap; }}
  .bar-track {{ height: 12px; background: #F1F5F9; border-radius: 6px; overflow: hidden; }}
  .bar-fill {{ height: 100%; background: linear-gradient(90deg, #DB2777, #7C3AED); border-radius: 6px; }}
  .bar-val {{ font-size: 12px; font-weight: 700; color: var(--muted); text-align: right; }}
  .alert-warn {{
    background: #FFFBEB; border: 1px solid #FDE68A; color: #92400E;
    border-radius: 10px; padding: 12px 16px; margin-bottom: 18px; font-size: 13px;
  }}
  .alert-warn ul {{ margin: 6px 0 0 18px; padding: 0; }}
  .modal-backdrop {{
    display: none; position: fixed; inset: 0; background: rgba(15,23,42,0.55);
    z-index: 999; align-items: center; justify-content: center; padding: 20px;
  }}
  .modal-backdrop.open {{ display: flex; }}
  .modal {{
    background: #FFFFFF; border-radius: 14px; max-width: 820px; width: 100%;
    max-height: 88vh; overflow-y: auto; padding: 24px 26px;
    box-shadow: 0 20px 50px rgba(15,23,42,0.28);
  }}
  .mono {{
    font-family: ui-monospace, SFMono-Regular, Menlo, Monaco, Consolas, monospace;
    background: #F1F5F9; padding: 10px 12px; border-radius: 8px; font-size: 12px;
    word-break: break-all; white-space: pre-wrap; border: 1px solid #E2E8F0;
  }}
  .detail-grid {{
    display: grid; grid-template-columns: repeat(auto-fit, minmax(160px, 1fr));
    gap: 10px; margin: 14px 0;
  }}
  .detail-item {{ background: #F8FAFC; border: 1px solid var(--border); border-radius: 8px; padding: 8px 11px; }}
  .detail-item .k {{ font-size: 10.5px; text-transform: uppercase; color: var(--muted); font-weight: 700; }}
  .detail-item .v {{ font-size: 13.5px; font-weight: 700; margin-top: 2px; }}
  .muted {{ color: var(--muted); font-size: 13px; }}
</style>
</head>
<body>
<header>
  <h1>SMAUG — Simple Mitochondrial ORF Finder</h1>
  <div class="sub">
    {name_html}{acc_html} &bull;
    {genome.length:,} bp ({_esc(genome.topology)}) &bull; GC {genome.gc_content:.1f}% &bull;
    Genetic Code Table {result.config.genetic_code} &bull; Preset: {_esc(result.config.preset)} &bull;
    Generated {_esc(result.generated_at)}
  </div>
</header>

<div class="container">
  {warnings_html}

  <div class="kpi-grid">
    <div class="kpi">
      <div class="lbl">Genome Length</div>
      <div class="val">{genome.length:,} bp</div>
      <div class="hint">GC {genome.gc_content:.1f}% &bull; {len(genome.features)} canonical genes</div>
    </div>
    <div class="kpi accent">
      <div class="lbl">Hidden ORFs Found</div>
      <div class="val">{len(orfs)}</div>
      <div class="hint">Range: {result.config.min_aa}–{result.config.max_aa} aa</div>
    </div>
    <div class="kpi">
      <div class="lbl">Inside / Overlapping Genes</div>
      <div class="val">{inside_gene_count}</div>
      <div class="hint">{len(orfs) - inside_gene_count} intergenic</div>
    </div>
    <div class="kpi">
      <div class="lbl">Curated MDP Matches</div>
      <div class="val">{mdp_count}</div>
      <div class="hint">Humanin / MOTS-c / SHLPs screen</div>
    </div>
    <div class="kpi ok">
      <div class="lbl">NCBI BLAST Hits</div>
      <div class="val">{blast_hit_count}</div>
      <div class="hint">{'Enabled (' + _esc(result.config.blast.database) + ')' if result.config.blast.enabled else 'Offline / not run'}</div>
    </div>
  </div>

  <div class="tabs">
    <button class="tab-btn active" onclick="switchTab('tab-circ', this)">Circular Genome Map</button>
    <button class="tab-btn" onclick="switchTab('tab-host', this)">Host-Gene Architecture</button>
    <button class="tab-btn" onclick="switchTab('tab-table', this)">Hidden ORFs Table ({len(orfs)})</button>
  </div>

  <div id="tab-circ" class="tab-pane active">
    <div class="card">
      <div class="card-head">
        <h2>Circular Mitochondrial Map &amp; Hidden ORFs</h2>
        <div class="btn-group">
          <button class="secondary" onclick="downloadSvg('smaug-circular-svg', '{_esc(stem)}_circular_map.svg')">Download SVG</button>
          <button class="primary" onclick="downloadPng('smaug-circular-svg', '{_esc(stem)}_circular_map_300dpi.png', 3)">Download PNG (300 DPI)</button>
        </div>
      </div>
      <p class="muted" style="margin-top:0">Click any hidden ORF arc on the inner tracks to inspect its host gene, sequence, biophysical profile, and BLAST hits.</p>
      <div class="svg-wrap">{circ_svg}</div>
    </div>

    <div class="card">
      <div class="card-head">
        <h2>Hidden ORFs Distribution by Host Gene</h2>
        <span class="muted">Click a host gene bar to filter the ORF table</span>
      </div>
      {"".join(host_bars_html)}
    </div>
  </div>

  <div id="tab-host" class="tab-pane">
    <div class="card">
      <div class="card-head">
        <h2>Host-Gene Zoom Architecture (Which Gene Contains Each Hidden ORF)</h2>
        <div class="btn-group">
          <button class="secondary" onclick="downloadSvg('smaug-host-svg', '{_esc(stem)}_host_genes.svg')">Download SVG</button>
          <button class="primary" onclick="downloadPng('smaug-host-svg', '{_esc(stem)}_host_genes_300dpi.png', 3)">Download PNG (300 DPI)</button>
        </div>
      </div>
      <div class="svg-wrap">{h_svg}</div>
    </div>
  </div>

  <div id="tab-table" class="tab-pane">
    <div class="card">
      <div class="card-head">
        <h2>Annotated Hidden ORFs</h2>
        <div class="muted" id="row-count"></div>
      </div>
      <div class="filters">
        <input id="q-search" type="text" placeholder="Search ID, host gene, sequence, BLAST..." oninput="renderTable()" style="min-width:240px"/>
        <select id="f-host" onchange="renderTable()">
          <option value="">All Host Genes</option>
          {host_options}
        </select>
        <select id="f-ctx" onchange="renderTable()">
          <option value="">All Genomic Contexts</option>
          {context_options}
        </select>
        <select id="f-strand" onchange="renderTable()">
          <option value="">Both Strands</option>
          <option value="+">+ strand</option>
          <option value="-">- strand</option>
        </select>
        <label style="font-size:12.5px;display:flex;align-items:center;gap:5px;">
          <input id="f-special" type="checkbox" onchange="renderTable()"/> Hits / MDPs only
        </label>
        <button class="secondary" onclick="resetFilters()">Reset</button>
      </div>
      <div class="table-wrap">
        <table>
          <thead>
            <tr>
              <th onclick="sortBy('orf_id')">ORF ID</th>
              <th onclick="sortBy('start')">Coords</th>
              <th onclick="sortBy('strand_symbol')">Strand / Frame</th>
              <th onclick="sortBy('aa_length')">Len (aa)</th>
              <th onclick="sortBy('start_codon')">Start</th>
              <th onclick="sortBy('primary_host_gene')">Host Gene</th>
              <th onclick="sortBy('genomic_context')">Localization</th>
              <th onclick="sortBy('mdp_score')">Score</th>
              <th onclick="sortBy('chance_evalue')" title="ORFs at least this long expected by chance in a random genome of the same length and composition">Chance E</th>
              <th>MDP / BLAST Annotation</th>
            </tr>
          </thead>
          <tbody id="orf-tbody"></tbody>
        </table>
      </div>
    </div>
  </div>
</div>

<div id="orf-modal" class="modal-backdrop" onclick="if(event.target===this) closeModal()">
  <div class="modal" id="orf-modal-body"></div>
</div>

<script>
const ORFS = {orfs_json};
const CTX_COLORS = {json.dumps({k: v[0] for k, v in CONTEXT_COLORS.items()})};
let sortCol = 'mdp_score';
let sortAsc = false;

function switchTab(id, btn) {{
  document.querySelectorAll('.tab-pane').forEach(el => el.classList.remove('active'));
  document.querySelectorAll('.tab-btn').forEach(el => el.classList.remove('active'));
  document.getElementById(id).classList.add('active');
  if (btn) btn.classList.add('active');
}}

function filterByHost(hostName) {{
  document.getElementById('f-host').value = hostName;
  const tabBtns = document.querySelectorAll('.tab-btn');
  switchTab('tab-table', tabBtns[2]);
  renderTable();
}}

function resetFilters() {{
  document.getElementById('q-search').value = '';
  document.getElementById('f-host').value = '';
  document.getElementById('f-ctx').value = '';
  document.getElementById('f-strand').value = '';
  document.getElementById('f-special').checked = false;
  renderTable();
}}

function sortBy(col) {{
  if (sortCol === col) sortAsc = !sortAsc;
  else {{ sortCol = col; sortAsc = (col === 'orf_id' || col === 'start' || col === 'primary_host_gene'); }}
  renderTable();
}}

function esc(s) {{
  return String(s ?? '').replace(/&/g,'&amp;').replace(/</g,'&lt;').replace(/>/g,'&gt;').replace(/"/g,'&quot;').replace(/'/g,'&#39;');
}}

function renderTable() {{
  const q = document.getElementById('q-search').value.trim().toLowerCase();
  const host = document.getElementById('f-host').value;
  const ctx = document.getElementById('f-ctx').value;
  const strand = document.getElementById('f-strand').value;
  const special = document.getElementById('f-special').checked;

  let rows = ORFS.filter(o => {{
    const h = o.primary_host_gene || 'Intergenic';
    if (host && h !== host) return false;
    if (ctx && o.genomic_context !== ctx) return false;
    if (strand && o.strand_symbol !== strand) return false;
    if (special && !o.known_mdp_match && !(o.blast_hits && o.blast_hits.length)) return false;
    if (q) {{
      const hay = [
        o.orf_id, h, o.host_summary, o.aa_sequence, o.annotation_product,
        o.known_mdp_match || '',
        ...(o.blast_hits || []).map(b => b.accession + ' ' + b.title)
      ].join(' ').toLowerCase();
      if (!hay.includes(q)) return false;
    }}
    return true;
  }});

  rows.sort((a, b) => {{
    let va = a[sortCol], vb = b[sortCol];
    if (va == null) va = '';
    if (vb == null) vb = '';
    if (typeof va === 'number' && typeof vb === 'number') return sortAsc ? va - vb : vb - va;
    return sortAsc ? String(va).localeCompare(String(vb)) : String(vb).localeCompare(String(va));
  }});

  document.getElementById('row-count').textContent = `Showing ${{rows.length}} of ${{ORFS.length}} hidden ORFs`;
  const tbody = document.getElementById('orf-tbody');
  tbody.innerHTML = rows.map(o => {{
    const h = o.primary_host_gene || 'Intergenic';
    const ccol = CTX_COLORS[o.genomic_context] || '#475569';
    let badges = '';
    if (o.known_mdp_match) badges += `<span class="badge badge-mdp">★ ${{esc(o.known_mdp_match.split(' (')[0])}} (${{o.known_mdp_identity}}%)</span> `;
    if (o.blast_hits && o.blast_hits.length) {{
      const b = o.blast_hits[0];
      badges += `<span class="badge badge-blast">BLAST ${{esc(b.accession)}} (${{b.identity_pct}}% | E=${{Number(b.evalue).toExponential(1)}})</span>`;
    }}
    if (!badges) badges = `<span class="muted">${{esc(o.annotation_product)}}</span>`;
    return `<tr style="cursor:pointer" data-orf-id="${{esc(o.orf_id)}}">
      <td><strong>${{esc(o.orf_id)}}</strong></td>
      <td>${{o.start.toLocaleString()}}..${{o.end.toLocaleString()}}</td>
      <td>${{esc(o.strand_symbol)}} (${{o.frame > 0 ? '+'+o.frame : o.frame}})</td>
      <td><strong>${{o.aa_length}}</strong></td>
      <td>${{esc(o.start_codon)}}→${{esc(o.stop_codon)}}</td>
      <td><span class="badge badge-host">${{esc(h)}}</span></td>
      <td><span class="badge badge-ctx" style="background:${{ccol}}">${{esc(o.genomic_context.replaceAll('_',' '))}}</span></td>
      <td><strong>${{o.mdp_score}}</strong></td>
      <td>${{o.chance_evalue == null ? '' : o.chance_evalue}}</td>
      <td>${{badges}}</td>
    </tr>`;
  }}).join('');
}}

function openOrf(orfId) {{
  const o = ORFS.find(x => x.orf_id === orfId);
  if (!o) return;
  let blastHtml = '<p class="muted">No NCBI BLAST hits recorded (status: ' + esc(o.blast_status) + ').</p>';
  if (o.blast_hits && o.blast_hits.length) {{
    blastHtml = o.blast_hits.map((b, i) => `
      <div style="border:1px solid #E2E8F0;border-radius:8px;padding:10px 12px;margin-bottom:8px;">
        <div><strong>#${{i+1}} ${{esc(b.accession)}}</strong> — ${{esc(b.title)}}</div>
        <div class="muted" style="margin:3px 0 6px;">E-value: <strong>${{Number(b.evalue).toExponential(2)}}</strong> &bull;
          Identity: <strong>${{b.identity_pct}}%</strong> &bull; Coverage: <strong>${{b.query_coverage_pct}}%</strong> &bull;
          Bit score: <strong>${{b.bit_score}}</strong></div>
        ${{b.query_seq ? `<div class="mono">Q: ${{esc(b.query_seq)}}\n   ${{esc(b.midline)}}\nS: ${{esc(b.subject_seq)}}</div>` : ''}}
      </div>
    `).join('');
  }}
  if (o.blast_inferred_from) {{
    blastHtml = '<p class="muted">Not searched for this ORF: values inferred from the representative of '
      + esc(o.blast_inferred_from) + '.</p>' + blastHtml;
  }}

  let overlapsHtml = '<p class="muted">Intergenic (no direct canonical gene overlap).</p>';
  if (o.host_overlaps && o.host_overlaps.length) {{
    overlapsHtml = '<ul>' + o.host_overlaps.map(h =>
      `<li><strong>${{esc(h.gene_name)}}</strong> (${{esc(h.gene_type)}}) — ${{esc(h.strand_relation)}}, ${{esc(h.containment)}}, ` +
      `${{h.overlap_bp}} bp (${{h.orf_coverage_pct}}% of ORF), gene pos ${{h.relative_start_in_gene || '?'}}..${{h.relative_end_in_gene || '?'}}` +
      `${{h.frame_shift !== null ? ', frame shift +' + h.frame_shift : ''}}</li>`
    ).join('') + '</ul>';
  }}

  document.getElementById('orf-modal-body').innerHTML = `
    <div style="display:flex;justify-content:space-between;align-items:center;gap:12px;">
      <h2 style="margin:0">${{esc(o.orf_id)}}</h2>
      <button class="secondary" onclick="closeModal()">Close</button>
    </div>
    <p style="margin:6px 0 10px;color:#334155;"><strong>${{esc(o.host_summary)}}</strong></p>
    <div class="detail-grid">
      <div class="detail-item"><div class="k">Coordinates</div><div class="v">${{o.start.toLocaleString()}}..${{o.end.toLocaleString()}} (${{esc(o.strand_symbol)}})</div></div>
      <div class="detail-item"><div class="k">Length</div><div class="v">${{o.aa_length}} aa / ${{o.nt_length}} nt</div></div>
      <div class="detail-item"><div class="k">Codons / Frame</div><div class="v">${{esc(o.start_codon)}}→${{esc(o.stop_codon)}} (${{o.frame > 0 ? '+'+o.frame : o.frame}})</div></div>
      <div class="detail-item"><div class="k">MW / pI</div><div class="v">${{o.molecular_weight_da}} Da / pI ${{o.isoelectric_point}}</div></div>
      <div class="detail-item"><div class="k">GRAVY / Charge</div><div class="v">${{o.gravy}} / ${{o.net_charge_ph74}}</div></div>
      <div class="detail-item"><div class="k">Priority Score</div><div class="v">${{o.mdp_score}} / 100</div></div>
    </div>
    <h4>Host Gene Localization</h4>
    ${{overlapsHtml}}
    <h4>Predicted Peptide Sequence (${{o.aa_length}} aa)</h4>
    <div class="mono">${{esc(o.aa_sequence)}}</div>
    <h4>Nucleotide Sequence (${{o.nt_length}} nt)</h4>
    <div class="mono">${{esc(o.nt_sequence)}}</div>
    <h4>NCBI BLAST Homology</h4>
    ${{blastHtml}}
  `;
  document.getElementById('orf-modal').classList.add('open');
}}

function closeModal() {{
  document.getElementById('orf-modal').classList.remove('open');
}}

function downloadSvg(svgId, filename) {{
  const svg = document.getElementById(svgId);
  if (!svg) return;
  const serializer = new XMLSerializer();
  const source = serializer.serializeToString(svg);
  const blob = new Blob([source], {{ type: 'image/svg+xml;charset=utf-8' }});
  const url = URL.createObjectURL(blob);
  const a = document.createElement('a');
  a.href = url; a.download = filename; a.click();
  setTimeout(() => URL.revokeObjectURL(url), 1000);
}}

function downloadPng(svgId, filename, scale) {{
  const svg = document.getElementById(svgId);
  if (!svg) return;
  const vb = svg.viewBox.baseVal;
  const w = vb && vb.width ? vb.width : svg.getBoundingClientRect().width;
  const h = vb && vb.height ? vb.height : svg.getBoundingClientRect().height;
  const serializer = new XMLSerializer();
  const source = serializer.serializeToString(svg);
  const svgBlob = new Blob([source], {{ type: 'image/svg+xml;charset=utf-8' }});
  const url = URL.createObjectURL(svgBlob);
  const img = new Image();
  img.onload = function() {{
    const canvas = document.createElement('canvas');
    canvas.width = Math.round(w * scale);
    canvas.height = Math.round(h * scale);
    const ctx = canvas.getContext('2d');
    ctx.fillStyle = '#FFFFFF';
    ctx.fillRect(0, 0, canvas.width, canvas.height);
    ctx.scale(scale, scale);
    ctx.drawImage(img, 0, 0, w, h);
    URL.revokeObjectURL(url);
    canvas.toBlob(function(pngBlob) {{
      const pUrl = URL.createObjectURL(pngBlob);
      const a = document.createElement('a');
      a.href = pUrl; a.download = filename; a.click();
      setTimeout(() => URL.revokeObjectURL(pUrl), 1000);
    }}, 'image/png', 1.0);
  }};
  img.src = url;
}}

// Delegated click handlers: data attributes only, no user text inside inline JS
document.getElementById('orf-tbody').addEventListener('click', ev => {{
  const tr = ev.target.closest('tr[data-orf-id]');
  if (tr) openOrf(tr.getAttribute('data-orf-id'));
}});
document.querySelectorAll('.bar-row[data-host]').forEach(el => {{
  el.addEventListener('click', () => filterByHost(el.getAttribute('data-host')));
}});

// Wire click handlers on inline SVG ORFs
document.querySelectorAll('.smaug-orf').forEach(el => {{
  el.addEventListener('click', () => openOrf(el.getAttribute('data-orf-id')));
}});
renderTable();
</script>
</body>
</html>
"""
