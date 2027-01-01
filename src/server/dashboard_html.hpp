#pragma once

// Embedded single-file dashboard served at GET /dashboard when `serve --dashboard` is enabled.
// No external assets: polls the existing /metrics JSON endpoint once per second and renders
// performance, cache, and speculation statistics plus derived warnings/errors.

namespace extensa::server {

inline constexpr const char* kDashboardHtml = R"EXTDASH(<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Extensa Dashboard</title>
<style>
  :root{
    --bg:#0a0a0a; --panel:#141414; --panel-2:#1e1e1e; --border:#2b2b2b; --hair:#1b1b1b;
    --text:#f0f0ee; --muted:#8c8c8a; --dim:#7e7e7c;
    --accent:#c8505a; --accent-dim:#6e2a31;
    --ok:#5cb87a; --ok-dim:#274d38;
    --warn:#e8b34b; --error:#e5646c; --info:#5b9dd9;
    --radius:2px;
    --serif:Georgia,"Times New Roman",serif;
    --mono:"Cascadia Mono","SF Mono",Consolas,"JetBrains Mono",monospace;
  }
  *{box-sizing:border-box;margin:0;padding:0}
  [hidden]{display:none!important}
  body{background:var(--bg);color:var(--text);font:14px/1.5 -apple-system,"Segoe UI",Roboto,"Helvetica Neue",sans-serif;min-height:100vh;display:flex;flex-direction:column}
  ::selection{background:var(--accent-dim);color:var(--text)}

  header{display:flex;align-items:center;gap:16px;padding:15px 24px;border-bottom:1px solid var(--border);background:var(--panel)}
  .brand{font-family:var(--serif);font-weight:700;font-size:19px;letter-spacing:.16em;color:var(--text);white-space:nowrap}
  .brand em{font-family:var(--mono);font-style:normal;font-size:10px;font-weight:600;letter-spacing:.1em;color:var(--accent);vertical-align:2px;margin-left:8px}
  .pill{display:inline-flex;align-items:center;gap:7px;padding:3px 12px;border-radius:999px;font-family:var(--mono);font-size:11px;font-weight:600;letter-spacing:.08em;border:1px solid var(--border);background:var(--panel-2);color:var(--muted)}
  .pill .dot{width:7px;height:7px;border-radius:50%;background:var(--muted)}
  .pill.ok{color:var(--ok);border-color:var(--ok-dim)}
  .pill.ok .dot{background:var(--ok);box-shadow:0 0 8px var(--ok)}
  .pill.warn{color:var(--warn);border-color:#6b5527}
  .pill.warn .dot{background:var(--warn)}
  .pill.error{color:var(--error);border-color:#6b2f34}
  .pill.error .dot{background:var(--error);box-shadow:0 0 8px var(--error)}
  .live{display:flex;align-items:center;gap:7px;color:var(--muted);font-family:var(--mono);font-size:11px;letter-spacing:.1em;text-transform:uppercase}
  .live .dot{width:6px;height:6px;border-radius:50%;background:var(--ok);animation:pulse 1.6s ease-in-out infinite}
  .live.dead .dot{background:var(--error);animation:none}
  @keyframes pulse{0%,100%{opacity:1}50%{opacity:.25}}
  .model{color:var(--dim);font-family:var(--mono);font-size:12px;margin-left:auto;letter-spacing:.02em}

  .tabs{display:flex;gap:2px;padding:0 18px;background:var(--panel);border-bottom:1px solid var(--border)}
  .tabs button{appearance:none;background:none;border:none;border-bottom:2px solid transparent;color:var(--muted);font-family:var(--mono);font-size:11px;text-transform:uppercase;letter-spacing:.14em;padding:11px 16px;cursor:pointer;transition:color .15s}
  .tabs button:hover{color:var(--text)}
  .tabs button.active{color:var(--accent);border-bottom-color:var(--accent)}
  .tabpage[hidden]{display:none}

  main{flex:1;padding:20px 24px;display:flex;flex-direction:column;gap:16px;max-width:1280px;width:100%;margin:0 auto}

  #alerts{display:flex;flex-direction:column;gap:8px}
  .alert{display:flex;align-items:center;gap:12px;padding:9px 14px;border-radius:var(--radius);border:1px solid var(--border);background:var(--panel);font-size:13px}
  .alert .tag{font-family:var(--mono);font-size:10px;font-weight:700;letter-spacing:.1em;padding:2px 8px;border-radius:999px;flex:none}
  .alert.error{border-color:#6b2f34}
  .alert.error .tag{background:rgba(229,100,108,.15);color:var(--error)}
  .alert.warn{border-color:#6b5527}
  .alert.warn .tag{background:rgba(232,179,75,.13);color:var(--warn)}
  .alert.ok{color:var(--muted);border-color:var(--hair)}
  .alert.ok .tag{background:rgba(92,184,122,.13);color:var(--ok)}

  .kpis{display:grid;gap:12px}
  .kpis-3{grid-template-columns:repeat(3,1fr)}
  .kpis-4{grid-template-columns:repeat(4,1fr)}
  .card{position:relative;background:var(--panel);border:1px solid var(--border);border-radius:var(--radius);padding:16px 18px;display:flex;flex-direction:column;gap:7px;transition:border-color .15s}
  .card:hover{border-color:#3a3a3a}
  .card .label{font-family:var(--mono);color:var(--muted);font-size:10.5px;text-transform:uppercase;letter-spacing:.12em}
  .card .value{font-family:var(--mono);font-size:25px;font-weight:600;font-variant-numeric:tabular-nums;letter-spacing:-.02em;line-height:1.1}
  .card .value small{font-size:12px;color:var(--muted);font-weight:400;letter-spacing:0}
  .card .sub{color:var(--dim);font-size:11px;font-family:var(--mono);margin-top:auto;letter-spacing:.01em}
  .card.hero .value{color:var(--accent);font-size:40px;letter-spacing:-.03em}
  .card.hero .spark{margin-top:6px}
  .card.hero .sub{margin-top:2px}
  .value.sm{font-size:15px;line-height:1.35}

  .framed::before,.framed::after{content:"";position:absolute;width:11px;height:11px;border-style:solid;border-color:var(--muted);opacity:.45;pointer-events:none}
  .framed::before{top:-1px;left:-1px;border-width:1px 0 0 1px}
  .framed::after{bottom:-1px;right:-1px;border-width:0 1px 1px 0}

  .bar{height:6px;border-radius:999px;background:var(--panel-2);border:1px solid var(--hair);overflow:hidden}
  .bar>i{display:block;height:100%;background:var(--accent);border-radius:999px;transition:width .4s ease}
  .bar>i.warn{background:var(--warn)}
  .bar>i.error{background:var(--error)}

  .panels{display:grid;grid-template-columns:repeat(3,1fr);gap:12px}
  .panel{background:var(--panel);border:1px solid var(--border);border-radius:var(--radius);padding:18px 20px}
  .panel h2{font-family:var(--mono);font-size:11px;text-transform:uppercase;letter-spacing:.12em;color:var(--muted);margin-bottom:14px;font-weight:600;display:flex;align-items:baseline;gap:8px}
  .row{display:flex;justify-content:space-between;align-items:baseline;gap:12px;padding:8px 0;border-bottom:1px solid var(--hair);font-size:13px}
  .row:last-child{border-bottom:none;padding-bottom:0}
  .row .k{color:var(--muted)}
  .row .v{font-family:var(--mono);font-variant-numeric:tabular-nums;color:var(--text)}
  .row .v.good{font-weight:600;color:var(--ok)}
  .row .v.bad{color:var(--warn)}
  .row .v.note{color:var(--dim);font-size:12px}

  .ring-wrap{display:flex;align-items:center;gap:18px;margin-bottom:14px}
  .ring{transform:rotate(-90deg)}
  .ring .track{stroke:var(--panel-2)}
  .ring .fill{stroke:var(--accent);transition:stroke-dashoffset .5s ease}
  .ring-label{font-family:var(--mono);font-size:24px;font-weight:600;font-variant-numeric:tabular-nums}
  .ring-sub{color:var(--muted);font-size:11px;font-family:var(--mono);text-transform:uppercase;letter-spacing:.1em}

  svg.spark{width:100%;height:44px;display:block}
  svg.spark .base{stroke:var(--hair);stroke-width:1}
  svg.spark .line{fill:none;stroke:var(--accent);stroke-width:1.75;stroke-linejoin:round;stroke-linecap:round}
  svg.spark .line.alt{stroke:var(--muted)}
  svg.spark .area{fill:rgba(200,80,90,.10);stroke:none}

  .ledger-wrap{max-height:440px;overflow:auto;border-top:1px solid var(--hair)}
  table.ledger{width:100%;border-collapse:collapse;font-family:var(--mono);font-size:12px}
  table.ledger th{text-align:left;color:var(--muted);font-weight:600;text-transform:uppercase;letter-spacing:.1em;font-size:10px;padding:8px;border-bottom:1px solid var(--border);position:sticky;top:0;background:var(--panel);z-index:1}
  table.ledger td{padding:7px 8px;border-bottom:1px solid var(--hair);font-variant-numeric:tabular-nums;color:var(--text)}
  table.ledger td.num,table.ledger th.num{text-align:right}
  table.ledger tbody tr:hover td{background:var(--panel-2)}
  table.ledger td .mut{color:var(--dim)}
  .out{display:inline-flex;align-items:center;gap:6px;font-size:10px;letter-spacing:.08em;text-transform:uppercase}
  .out::before{content:"";width:6px;height:6px;background:currentColor;flex:none}
  .out.o{color:var(--info)}
  .out.c{color:var(--warn)}
  .out.e{color:var(--error)}
  .ledger-controls{display:flex;gap:8px;align-items:center;margin-bottom:10px;flex-wrap:wrap}
  .ledger-controls button,.ledger-controls select{appearance:none;background:var(--panel-2);border:1px solid var(--border);color:var(--muted);font-family:var(--mono);font-size:11px;padding:4px 10px;border-radius:var(--radius);cursor:pointer;letter-spacing:.06em}
  .ledger-controls button:hover,.ledger-controls select:hover{color:var(--text);border-color:#3a3a3a}
  .ledger-controls button.active{color:var(--accent);border-color:var(--accent-dim)}
  .ledger-controls .spacer{margin-left:auto}
  .ledger-controls .count{color:var(--dim);font-family:var(--mono);font-size:11px}
  table.ledger td.f-ok{color:var(--ok)}
  table.ledger td.f-warn{color:var(--warn)}
  table.ledger td.f-err{color:var(--error)}
  table.ledger td .err-reason{display:block;color:var(--error);font-size:10.5px;margin-top:2px;opacity:.85}
  .mp{display:grid;grid-template-columns:max-content 1fr max-content;gap:9px 14px;align-items:center}
  .mp .k{color:var(--muted);font-family:var(--mono);font-size:11px;text-transform:uppercase;letter-spacing:.08em;white-space:nowrap}
  .mp .v{font-family:var(--mono);font-variant-numeric:tabular-nums;color:var(--text);font-size:12px;text-align:right;min-width:78px}
  .mp .bar{height:7px}

  .hw-empty{display:flex;flex-direction:column;align-items:center;justify-content:center;gap:10px;padding:48px 20px;text-align:center}
  .hw-empty .glyph{font-family:var(--mono);font-size:34px;color:var(--dim)}
  .hw-empty .msg{color:var(--muted);font-family:var(--mono);font-size:12px;letter-spacing:.04em}

  footer{padding:11px 24px;border-top:1px solid var(--border);color:var(--muted);font-size:11.5px;display:flex;gap:22px;align-items:center;background:var(--panel);font-family:var(--mono);flex-wrap:wrap}
  footer .mono{font-family:var(--mono)}
  footer .poll{display:inline-flex;align-items:center;gap:7px}
  footer .poll::before{content:"";width:6px;height:6px;border-radius:50%;background:var(--accent);animation:pulse 1.6s ease-in-out infinite}
  footer .right{margin-left:auto;color:var(--dim)}
  body::after{content:"";position:fixed;inset:8px;pointer-events:none;z-index:50;
    background:
      linear-gradient(var(--muted),var(--muted)) top left / 16px 1px,
      linear-gradient(var(--muted),var(--muted)) top left / 1px 16px,
      linear-gradient(var(--muted),var(--muted)) top right / 16px 1px,
      linear-gradient(var(--muted),var(--muted)) top right / 1px 16px,
      linear-gradient(var(--muted),var(--muted)) bottom left / 16px 1px,
      linear-gradient(var(--muted),var(--muted)) bottom left / 1px 16px,
      linear-gradient(var(--muted),var(--muted)) bottom right / 16px 1px,
      linear-gradient(var(--muted),var(--muted)) bottom right / 1px 16px;
    background-repeat:no-repeat}

  @media (max-width:980px){
    .kpis-3,.kpis-4{grid-template-columns:repeat(2,1fr)}
    .panels{grid-template-columns:1fr}
  }
  @media (max-width:640px){
    .kpis-3,.kpis-4{grid-template-columns:1fr}
    header{flex-wrap:wrap}
    .model{margin-left:0;width:100%}
  }
</style>)EXTDASH" R"EXTDASH(
</head>
<body>
<header>
  <div class="brand">EXTENSA<em>@@VER@@</em></div>
  <div class="pill" id="status-pill"><span class="dot"></span><span id="status-text">connecting…</span></div>
  <div class="live" id="live"><span class="dot"></span><span id="live-text">live</span></div>
  <div class="model" id="model">—</div>
</header>

<nav class="tabs" role="tablist" aria-label="Dashboard sections">
  <button data-tab="overview" class="active" role="tab" id="tabbtn-overview" aria-controls="tab-overview" aria-selected="true">Overview</button>
  <button data-tab="prefill" role="tab" id="tabbtn-prefill" aria-controls="tab-prefill" aria-selected="false" tabindex="-1">Prefill</button>
  <button data-tab="requests" role="tab" id="tabbtn-requests" aria-controls="tab-requests" aria-selected="false" tabindex="-1">Requests</button>
  <button data-tab="hw" role="tab" id="tabbtn-hw" aria-controls="tab-hw" aria-selected="false" tabindex="-1">Hardware</button>
</nav>

<main>
  <section id="tab-overview" class="tabpage" role="tabpanel" aria-labelledby="tabbtn-overview" tabindex="0">
  <section id="alerts" role="status" aria-live="polite"></section>

  <section class="kpis kpis-3">
    <div class="card hero framed">
      <div class="label">Decode throughput</div>
      <div class="value"><span id="tps">—</span> <small>tok/s</small></div>
      <div class="sub" id="tps-range">—</div>
      <svg class="spark" id="spark" viewBox="0 0 240 44" preserveAspectRatio="none" aria-hidden="true">
        <line class="base" x1="0" y1="40" x2="240" y2="40"></line>
        <polygon class="area" id="spark-area" points=""></polygon>
        <polyline class="line" id="spark-line" points=""></polyline>
      </svg>
    </div>
    <div class="card">
      <div class="label">Prefill throughput</div>
      <div class="value"><span id="pf-tps2">—</span> <small>tok/s</small></div>
      <div class="sub" id="pf-tps2-sub">no request yet</div>
      <svg class="spark" id="spark-pf" viewBox="0 0 240 44" preserveAspectRatio="none" aria-hidden="true">
        <line class="base" x1="0" y1="40" x2="240" y2="40"></line>
        <polyline class="line alt" id="spark-pf-line" points=""></polyline>
      </svg>
    </div>
    <div class="card">
      <div class="label">Time to first token</div>
      <div class="value"><span id="ttft2">—</span> <small>s</small></div>
      <div class="sub" id="ttft2-sub">no request yet</div>
      <svg class="spark" id="spark-ttft" viewBox="0 0 240 44" preserveAspectRatio="none" aria-hidden="true">
        <line class="base" x1="0" y1="40" x2="240" y2="40"></line>
        <polyline class="line alt" id="spark-ttft-line" points=""></polyline>
      </svg>
    </div>
  </section>

  <section class="kpis kpis-4">
    <div class="card">
      <div class="label">Requests</div>
      <div class="value" id="requests">—</div>
      <div class="sub" id="req-sub">admissions · incl. cancelled/errored</div>
    </div>
    <div class="card">
      <div class="label">Decode tokens</div>
      <div class="value" id="tokens">—</div>
      <div class="sub" id="tok-sub">lifetime · decode-only</div>
    </div>
    <div class="card">
      <div class="label">Context usage</div>
      <div class="value"><span id="ctx-pos">—</span> <small>/ <span id="ctx-max">—</span></small></div>
      <div class="bar"><i id="ctx-bar" style="width:0%"></i></div>
      <div class="sub" id="ctx-sub">—</div>
    </div>
    <div class="card">
      <div class="label">KV spill</div>
      <div class="value" id="kv-spill">—</div>
      <div class="sub" id="kv-pct">—</div>
      <div class="sub" id="kv-sub">Δ per poll: —</div>
    </div>
  </section>

  <section class="panel framed" id="mem-pressure">
    <h2>Memory pressure</h2>
    <div class="mp">
      <span class="k">KV VRAM cap</span>
      <div class="bar"><i id="mp-kv-bar" style="width:0%"></i></div>
      <span class="v" id="mp-kv">—</span>
      <span class="k">KV spill</span>
      <div class="bar"><i id="mp-spill-bar" style="width:0%"></i></div>
      <span class="v" id="mp-spill">—</span>
      <span class="k">Disk cache</span>
      <div class="bar"><i id="mp-disk-bar" style="width:0%"></i></div>
      <span class="v" id="mp-disk">—</span>
    </div>
  </section>

  <section class="panels">
    <div class="panel framed">
      <h2>Prefix cache</h2>
      <div class="ring-wrap">
        <svg class="ring" width="96" height="96" viewBox="0 0 72 72" aria-hidden="true">
          <circle class="track" cx="36" cy="36" r="30" fill="none" stroke-width="6"></circle>
          <circle class="fill" id="ring-prefix" cx="36" cy="36" r="30" fill="none" stroke-width="6"
                  stroke-dasharray="188.5" stroke-dashoffset="188.5" stroke-linecap="round"></circle>
        </svg>
        <div>
          <div class="ring-label" id="prefix-hit">—</div>
          <div class="ring-sub">hit ratio</div>
        </div>
      </div>
      <div class="row"><span class="k">Hits / misses</span><span class="v" id="prefix-hm">—</span></div>
      <div class="row"><span class="k">Windowed hit ratio</span><span class="v" id="prefix-win">—</span></div>
      <div class="row"><span class="k">Tokens saved</span><span class="v" id="prefix-saved">—</span></div>
      <div class="row"><span class="k">Disk hits / saves</span><span class="v" id="prefix-diskhits">—</span></div>
      <div class="row"><span class="k">Evictions</span><span class="v" id="prefix-evict">—</span></div>
      <div class="row"><span class="k">Disk cache</span><span class="v" id="prefix-disk">—</span></div>
    </div>

    <div class="panel framed">
      <h2>Expert cache</h2>
      <div class="ring-wrap">
        <svg class="ring" width="96" height="96" viewBox="0 0 72 72" aria-hidden="true">
          <circle class="track" cx="36" cy="36" r="30" fill="none" stroke-width="6"></circle>
          <circle class="fill" id="ring-expert" cx="36" cy="36" r="30" fill="none" stroke-width="6"
                  stroke-dasharray="188.5" stroke-dashoffset="188.5" stroke-linecap="round"></circle>
        </svg>
        <div>
          <div class="ring-label" id="expert-hit">—</div>
          <div class="ring-sub">decode hit ratio</div>
        </div>
      </div>
      <div class="row"><span class="k">Hits / misses</span><span class="v" id="expert-hm">—</span></div>
      <div class="row"><span class="k">Decode hits</span><span class="v" id="expert-dec">—</span></div>
      <div class="row"><span class="k">Overall hit ratio</span><span class="v" id="expert-dec-hr">—</span></div>
      <div class="row"><span class="k">Windowed hit ratio</span><span class="v" id="expert-win">—</span></div>
      <div class="row"><span class="k">Active expert slots</span><span class="v" id="expert-slots">—</span></div>
      <div class="row"><span class="k">Host pin ratio</span><span class="v" id="expert-pin">—</span></div>
      <div class="row"><span class="k">Miss semantics</span><span class="v note">miss = expert streamed from host RAM / NVMe</span></div>
    </div>

    <div class="panel framed">
      <h2>Speculative decoding</h2>
      <div class="row"><span class="k">Drafter</span><span class="v" id="spec-enabled">—</span></div>
      <div class="row"><span class="k">Rounds</span><span class="v" id="spec-rounds">—</span></div>
      <div class="row"><span class="k">Drafted → accepted</span><span class="v" id="spec-acc">—</span></div>
      <div class="row"><span class="k">Acceptance rate</span><span class="v" id="spec-rate">—</span></div>
      <div class="row"><span class="k">Windowed acceptance</span><span class="v" id="spec-win">—</span></div>
      <div class="row"><span class="k">Wasted drafts / round</span><span class="v" id="spec-waste">—</span></div>
      <div class="row"><span class="k">Branch-B wins</span><span class="v" id="spec-bwins">—</span></div>
      <div class="row"><span class="k">Avg tokens / round</span><span class="v" id="spec-al">—</span></div>
      <div class="row"><span class="k">Grammar-forced tokens</span><span class="v" id="spec-grammar">—</span></div>
    </div>
  </section>
  </section>

  <section id="tab-prefill" class="tabpage" role="tabpanel" aria-labelledby="tabbtn-prefill" tabindex="0" hidden>
    <section class="kpis kpis-4">
      <div class="card">
        <div class="label">Prefill throughput</div>
        <div class="value"><span id="pf-tps">—</span> <small>tok/s</small></div>
        <div class="sub" id="pf-tps-sub">EWMA · uncached prompt tokens / s</div>
      </div>
      <div class="card">
        <div class="label">Time to first token</div>
        <div class="value"><span id="ttft">—</span> <small>s</small></div>
        <div class="sub" id="ttft-sub">EWMA from request dispatch</div>
      </div>
      <div class="card">
        <div class="label">Prefill latency</div>
        <div class="value"><span id="pf-sec">—</span> <small>s</small></div>
        <div class="sub" id="pf-sec-sub">EWMA</div>
      </div>
      <div class="card">
        <div class="label">Decode throughput</div>
        <div class="value"><span id="dec-tps">—</span> <small>tok/s</small></div>
        <div class="sub" id="dec-tps-sub">EWMA</div>
      </div>
    </section>
    <section class="panels">
      <div class="panel framed">
        <h2>Latency ledger · EWMA / max</h2>
        <div class="row"><span class="k">Prefill</span><span class="v" id="pf-ledger">—</span></div>
        <div class="row"><span class="k">Time to first token</span><span class="v" id="ttft-ledger">—</span></div>
        <div class="row"><span class="k">Decode</span><span class="v" id="dec-ledger">—</span></div>
      </div>
      <div class="panel framed">
        <h2>How these are measured</h2>
        <div class="row"><span class="k">Prefill tok/s</span><span class="v note">uncached prompt / prefill_sec</span></div>
        <div class="row"><span class="k">TTFT</span><span class="v note">dispatch → first streamed token</span></div>
        <div class="row"><span class="k">EWMA</span><span class="v note">alpha 0.2 over finished requests</span></div>
        <div class="row"><span class="k">Cache effect</span><span class="v note">prefix hits shrink prefill</span></div>
      </div>
    </section>
  </section>

  <section id="tab-requests" class="tabpage" role="tabpanel" aria-labelledby="tabbtn-requests" tabindex="0" hidden>
    <section class="kpis kpis-4">
      <div class="card">
        <div class="label">Completed</div>
        <div class="value" id="rq-completed">—</div>
        <div class="sub">finished generations</div>
      </div>
      <div class="card">
        <div class="label">Cancelled</div>
        <div class="value" id="rq-cancelled">—</div>
        <div class="sub">client disconnects</div>
      </div>
      <div class="card">
        <div class="label">Errored</div>
        <div class="value" id="rq-errored">—</div>
        <div class="sub">engine / prefill failures</div>
      </div>
      <div class="card">
        <div class="label">Rejected</div>
        <div class="value" id="rq-rejected">—</div>
        <div class="sub">503 · connection queue full</div>
      </div>
    </section>
    <section class="panels">
      <div class="panel framed" style="grid-column:1/-1">
        <h2>Recent requests <span class="ring-sub" id="rq-queue">· queue io 0 · gpu 0</span></h2>
        <div class="mp" id="queue-sat" style="margin-bottom:12px">
          <span class="k">IO queue</span>
          <div class="bar"><i id="qs-io-bar" style="width:0%"></i></div>
          <span class="v" id="qs-io">0 / 64</span>
          <span class="k">GPU queue</span>
          <div class="bar"><i id="qs-gpu-bar" style="width:0%"></i></div>
          <span class="v" id="qs-gpu">0 / 64</span>
        </div>
        <div class="ledger-controls">
          <button id="ledger-pause" type="button" aria-pressed="false">pause</button>
          <select id="ledger-filter" aria-label="Filter requests by outcome">
            <option value="all">all outcomes</option>
            <option value="o">ok</option>
            <option value="c">cancelled</option>
            <option value="e">errored</option>
          </select>
          <button id="ledger-sort" type="button" aria-label="Toggle sort order">sort: recent</button>
          <span class="spacer"></span>
          <span class="count" id="ledger-count"></span>
        </div>
        <div class="ledger-wrap">
          <table class="ledger">
            <thead>
              <tr>
                <th>time</th><th>id</th><th>out</th><th class="num">prompt</th><th class="num">cached</th>
                <th class="num">gen</th><th class="num">pf s</th><th class="num">pf tok/s</th><th class="num">dc s</th><th class="num">dec tok/s</th>
                <th class="num">ttft s</th><th>finish</th>
              </tr>
            </thead>
            <tbody id="ledger-body"></tbody>
          </table>
        </div>
      </div>
    </section>
  </section>

  <section id="tab-hw" class="tabpage" role="tabpanel" aria-labelledby="tabbtn-hw" tabindex="0" hidden>
    <section class="panel framed hw-empty" id="hw-none" hidden>
      <div class="glyph">—</div>
      <div class="msg">NVML unavailable on this host · no GPU telemetry</div>
    </section>
    <section class="kpis kpis-3" id="hw-cards">
      <div class="card">
        <div class="label">GPU</div>
        <div class="value sm" id="hw-name">—</div>
        <div class="sub" id="hw-temp">—</div>
        <div class="sub" id="hw-throttle">—</div>
        <div class="sub" id="hw-pstate-age">—</div>
      </div>
      <div class="card">
        <div class="label">Power draw</div>
        <div class="value"><span id="hw-power">—</span> <small>W</small></div>
        <div class="bar"><i id="hw-power-bar" style="width:0%"></i></div>
        <div class="sub" id="hw-power-sub">—</div>
      </div>
      <div class="card">
        <div class="label">GPU utilization</div>
        <div class="value"><span id="hw-util">—</span> <small>%</small></div>
        <div class="bar"><i id="hw-util-bar" style="width:0%"></i></div>
        <div class="sub" id="hw-util-sub">—</div>
      </div>
      <div class="card">
        <div class="label">VRAM</div>
        <div class="value"><span id="hw-vram">—</span> <small>/ <span id="hw-vram-max">—</span> GiB</small></div>
        <div class="bar"><i id="hw-vram-bar" style="width:0%"></i></div>
        <div class="sub" id="hw-vram-sub">—</div>
      </div>
      <div class="card">
        <div class="label">Memory util</div>
        <div class="value"><span id="hw-mem">—</span> <small>%</small></div>
        <div class="bar"><i id="hw-mem-bar" style="width:0%"></i></div>
        <div class="sub" id="hw-mem-sub">memory controller</div>
      </div>
      <div class="card">
        <div class="label">Fan</div>
        <div class="value"><span id="hw-fan">—</span> <small>%</small></div>
        <div class="bar"><i id="hw-fan-bar" style="width:0%"></i></div>
        <div class="sub" id="hw-fan-sub">fan duty</div>
      </div>
    </section>
  </section>
</main>

<footer>
  <span>updated <span class="mono" id="updated">—</span></span>
  <span class="poll">polling <span class="mono">/metrics</span> every 1 s</span>
  <span class="right" id="cuda-state"></span>
</footer>

<script>
"use strict";
const $ = (id) => document.getElementById(id);
const fmt = (n) => (n === null || n === undefined || isNaN(n)) ? "—" : Number(n).toLocaleString("en-US");
const pct = (x) => (x === null || x === undefined || isNaN(x)) ? "—" : (100 * x).toFixed(1) + "%";
const RING_C = 188.5;
)EXTDASH" R"EXTDASH(
let prevTok = null, prevT = 0, lastTps = null;
const tpsHist = [];
const pfHist = [];
const ttftHist = [];
let lastOk = 0;
let prevSnap = null;
let evictDelta = 0;
let lastMetrics = null;
let rejectedDelta = 0, erroredDelta = 0, decodeMissRate = null, stallPolls = 0;
let ledgerPaused = false, ledgerFilter = "all", ledgerSortDesc = true, lastLedgerSig = "";
let lastAlertSig = "";

function fSec(v) {
  if (typeof v !== "number" || !(v > 0)) return "—";
  if (v >= 120) return (v / 60).toFixed(1) + " min";
  return v.toFixed(v < 10 ? 2 : 1) + " s";
}
function ago(ts) {
  if (!ts || ts <= 0) return "never";
  const s = Math.max(0, Date.now() / 1000 - ts);
  if (s < 60) return Math.round(s) + "s ago";
  if (s < 3600) return Math.round(s / 60) + "m ago";
  if (s < 86400) return (s / 3600).toFixed(1) + "h ago";
  return (s / 86400).toFixed(1) + "d ago";
}
function escapeHtml(s) {
  return String(s).replace(/[&<>"']/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]));
}

const TAB_RENDER = { prefill: renderPrefill, requests: renderRequests, hw: renderHw };
const TAB_IDS = ["overview", "prefill", "requests", "hw"];
function selectTab(id) {
  document.querySelectorAll(".tabs button").forEach((x) => {
    const on = x.dataset.tab === id;
    x.classList.toggle("active", on);
    x.setAttribute("aria-selected", on ? "true" : "false");
    x.tabIndex = on ? 0 : -1;
  });
  for (const t of TAB_IDS) $("tab-" + t).hidden = t !== id;
  const fn = TAB_RENDER[id];
  if (fn && lastMetrics) fn(lastMetrics);
}
document.querySelectorAll(".tabs button").forEach((b) => {
  b.addEventListener("click", () => selectTab(b.dataset.tab));
  b.addEventListener("keydown", (e) => {
    const i = TAB_IDS.indexOf(b.dataset.tab);
    let j = -1;
    if (e.key === "ArrowRight" || e.key === "ArrowDown") j = (i + 1) % TAB_IDS.length;
    else if (e.key === "ArrowLeft" || e.key === "ArrowUp") j = (i - 1 + TAB_IDS.length) % TAB_IDS.length;
    else if (e.key === "Home") j = 0;
    else if (e.key === "End") j = TAB_IDS.length - 1;
    if (j >= 0) { e.preventDefault(); const nb = document.querySelector('.tabs button[data-tab="' + TAB_IDS[j] + '"]'); if (nb) { nb.focus(); selectTab(TAB_IDS[j]); } }
  });
});

(function wireLedger() {
  const pauseBtn = $("ledger-pause"), filterSel = $("ledger-filter"), sortBtn = $("ledger-sort");
  if (pauseBtn) pauseBtn.addEventListener("click", () => {
    ledgerPaused = !ledgerPaused;
    pauseBtn.textContent = ledgerPaused ? "resume" : "pause";
    pauseBtn.classList.toggle("active", ledgerPaused);
    pauseBtn.setAttribute("aria-pressed", ledgerPaused ? "true" : "false");
    lastLedgerSig = "";
    if (lastMetrics) renderRequests(lastMetrics);
  });
  if (filterSel) filterSel.addEventListener("change", () => { ledgerFilter = filterSel.value; lastLedgerSig = ""; if (lastMetrics) renderRequests(lastMetrics); });
  if (sortBtn) sortBtn.addEventListener("click", () => {
    ledgerSortDesc = !ledgerSortDesc;
    sortBtn.textContent = ledgerSortDesc ? "sort: recent" : "sort: oldest";
    lastLedgerSig = "";
    if (lastMetrics) renderRequests(lastMetrics);
  });
})();

function setRing(id, ratio) {
  const el = $(id);
  if (ratio === null || ratio === undefined || isNaN(ratio)) { el.setAttribute("stroke-dashoffset", RING_C); return; }
  const r = Math.max(0, Math.min(1, ratio));
  el.setAttribute("stroke-dashoffset", String(RING_C * (1 - r)));
  el.style.stroke = r >= 0.5 ? "var(--accent)" : (r >= 0.2 ? "var(--warn)" : "var(--error)");
}

function drawLineSpark(id, hist) {
  const el = $(id);
  if (hist.length < 2) { el.setAttribute("points", ""); return; }
  let lo = Math.min(...hist), hi = Math.max(...hist);
  if (hi - lo < 1e-9) { lo -= 1; hi += 1; } else { const pad = (hi - lo) * 0.3; lo -= pad; hi += pad; }
  const W = 240, H = 44;
  const step = W / (hist.length - 1);
  el.setAttribute("points", hist.map((v, i) =>
    (i * step).toFixed(1) + "," + (H - 4 - ((v - lo) / (hi - lo)) * (H - 8)).toFixed(1)).join(" "));
}

function drawSpark() {
  const W = 240, H = 44;
  if (tpsHist.length < 2) { $("spark-line").setAttribute("points", ""); $("spark-area").setAttribute("points", ""); return; }
  let lo = Math.min(...tpsHist), hi = Math.max(...tpsHist);
  if (hi - lo < 1e-9) { lo -= 1; hi += 1; } else { const pad = (hi - lo) * 0.3; lo -= pad; hi += pad; }
  const step = W / (tpsHist.length - 1);
  const pts = tpsHist.map((v, i) => (i * step).toFixed(1) + "," + (H - 4 - ((v - lo) / (hi - lo)) * (H - 8)).toFixed(1));
  $("spark-line").setAttribute("points", pts.join(" "));
  $("spark-area").setAttribute("points", "0," + H + " " + pts.join(" ") + " " + W + "," + H);
}

function renderAlerts(m) {
  const alerts = [];
  const status = m.status || "unknown";
  const hw = m.hw;
  const cap = m.capabilities || {};
  const q = m.queue || {};
  const rc = m.radix_prefix_cache || {};
  const wake = m.wake || {};

  if (status === "error" || m.cuda_healthy === false) {
    const reason = m.cuda_error || m.error || "CUDA unhealthy — engine teardown failed";
    alerts.push(["error", "ERROR", reason + " — check server logs; /metrics may return 503 until recovered"]);
  } else if (status === "sleeping") {
    alerts.push(["warn", "SLEEP", "Engine asleep — idle sleep released VRAM — send an inference request to wake it"]);
  }

  if (hw) {
    const vfrac = hw.vram_total > 0 ? hw.vram_used / hw.vram_total : 0;
    const freeGib = (hw.vram_free / 1073741824).toFixed(1);
    if (vfrac > 0.95) alerts.push(["error", "VRAM", "VRAM at " + (100 * vfrac).toFixed(0) + "% (" + freeGib + " GiB free) — OOM risk — reduce --ctx or KV mode"]);
    else if (vfrac > 0.9) alerts.push(["warn", "VRAM", "VRAM at " + (100 * vfrac).toFixed(0) + "% (" + freeGib + " GiB free) — headroom low"]);
    if (typeof hw.temp_c === "number" && hw.temp_c >= 90) alerts.push(["error", "TEMP", "GPU at " + hw.temp_c.toFixed(0) + "°C — thermal throttling likely — check cooling / power limit"]);
    else if (typeof hw.temp_c === "number" && hw.temp_c >= 80) alerts.push(["warn", "TEMP", "GPU at " + hw.temp_c.toFixed(0) + "°C — running hot — monitor cooling"]);
    const throttle = hw.throttle || "";
    if (/thermal|power/i.test(throttle)) alerts.push(["warn", "THROTTLE", "GPU throttling (" + throttle + ") — sustained perf reduced — check cooling / power limit"]);
  }

  if (m.kv_spill_pages > 0) alerts.push(["warn", "KV", m.kv_spill_pages + " KV page(s) spilled to host RAM / NVMe — decode is paying spill I/O — reduce context or raise KV VRAM"]);
  const ctxDenom = cap.kv_vram_cap_pages > 0 ? cap.kv_vram_cap_pages * (cap.kv_page_tokens || 1024) : (m.max_ctx || 0);
  if (ctxDenom > 0 && m.current_pos / ctxDenom > 0.9) {
    alerts.push(["warn", "CTX", "Context above 90% of KV capacity (" + fmt(m.current_pos) + " / " + fmt(ctxDenom) + " tokens) — reduce --ctx or accept spill"]);
  }

  if (erroredDelta > 0) alerts.push(["error", "REQ", erroredDelta + " request(s) errored in the last poll — inspect ledger error reasons + server logs"]);
  if (rejectedDelta > 0) alerts.push([rejectedDelta > 8 ? "error" : "warn", "REQ", rejectedDelta + " request(s) rejected (queue full) — reduce concurrency or raise io/gpu caps"]);

  const qmax = Math.max(q.io || 0, q.gpu || 0);
  if (qmax > 56) alerts.push(["error", "QUEUE", "Queue backlog " + (q.io || 0) + " io / " + (q.gpu || 0) + " gpu — near capacity — slow or stop incoming requests"]);
  else if (qmax > 32) alerts.push(["warn", "QUEUE", "Queue backlog " + (q.io || 0) + " io / " + (q.gpu || 0) + " gpu — building — watch for saturation"]);

  if (decodeMissRate !== null && decodeMissRate >= 0.42) alerts.push(["warn", "MOE", "Expert cache miss rate " + (100 * decodeMissRate).toFixed(0) + "% (windowed) — experts streaming from host — consider more slots or a warmer cache"]);

  if (stallPolls >= 8) alerts.push(["error", "STALL", "Engine awake but no token progress for " + stallPolls + " polls with a non-empty queue — possible deadlock — check server logs"]);

  if ((wake.failures || 0) > 0) alerts.push(["error", "WAKE", wake.failures + " wake failure(s) — last: " + (wake.last_error || "unknown") + " — engine may not load on demand"]);

  if (rc.disk_corrupt_deleted > 0) alerts.push(["warn", "DISK", rc.disk_corrupt_deleted + " corrupt disk-cache page(s) detected and deleted — disk cache may be unreliable"]);
  if (rc.disk_skipped_low_space > 0) alerts.push(["warn", "DISK", rc.disk_skipped_low_space + " disk-cache write(s) skipped — low free space — free up disk"]);
  if (rc.disk_enabled && rc.disk_budget_mib > 0 && rc.disk_mib / rc.disk_budget_mib > 0.9) {
    alerts.push(["warn", "DISK", "Disk cache above 90% of budget (" + rc.disk_mib.toFixed(0) + " / " + rc.disk_budget_mib.toFixed(0) + " MiB) — evictions imminent — raise budget or clear cache"]);
  }
  if (evictDelta > 5) alerts.push(["warn", "CACHE", "Eviction storm: " + evictDelta + " prefix-cache evictions in the last poll — prefix cache may be too small"]);

  if (alerts.length === 0) alerts.push(["ok", "OK", status === "awake" ? "No active warnings — engine awake, no pressure detected" : "No active warnings"]);

  const sig = alerts.map(a => a[0] + a[1] + a[2]).join("|");
  if (sig !== lastAlertSig) {
    lastAlertSig = sig;
    $("alerts").innerHTML = alerts.map(a =>
      '<div class="alert ' + a[0] + '"><span class="tag">' + a[1] + "</span><span>" + a[2] + "</span></div>").join("");
  }
}

function renderPrefill(m) {
  const pf = m.prefill || {};
  const f1 = (v) => (typeof v === "number" && v > 0) ? v.toFixed(1) : "—";
  const f2 = (v) => (typeof v === "number" && v > 0) ? v.toFixed(2) : "—";
  $("pf-tps").textContent = f1(pf.pf_tps_ewma);
  $("pf-tps-sub").textContent = "max " + f1(pf.pf_tps_max) + " tok/s · " + ago(pf.pf_tps_max_t);
  $("ttft").textContent = f2(pf.ttft_ewma);
  $("ttft-sub").textContent = "max " + f2(pf.ttft_max) + " s · " + ago(pf.ttft_max_t);
  $("pf-sec").textContent = f2(pf.pf_sec_ewma);
  $("pf-sec-sub").textContent = "max " + fSec(pf.pf_sec_max) + " · " + ago(pf.pf_sec_max_t);
  $("dec-tps").textContent = f1(pf.dec_tps_ewma);
  $("dec-tps-sub").textContent = "max " + f1(pf.dec_tps_max) + " tok/s · " + ago(pf.dec_tps_max_t);
  $("pf-ledger").textContent = f2(pf.pf_sec_ewma) + " / " + f2(pf.pf_sec_max) + " s";
  $("ttft-ledger").textContent = f2(pf.ttft_ewma) + " / " + f2(pf.ttft_max) + " s";
  $("dec-ledger").textContent = f2(pf.dec_sec_ewma) + " / " + f2(pf.dec_sec_max) + " s";
}

function renderRequests(m) {
  const pf = m.prefill || {};
  $("rq-completed").textContent = fmt(pf.completed);
  $("rq-cancelled").textContent = fmt(pf.cancelled);
  $("rq-errored").textContent = fmt(pf.errored);
  $("rq-rejected").textContent = fmt(pf.rejected);

  const q = m.queue || {};
  const cap = m.capabilities || {};
  const ioCap = cap.io_cap || 64, gpuCap = cap.gpu_cap || 64;
  const qIo = q.io || 0, qGpu = q.gpu || 0;
  const ioFrac = ioCap > 0 ? qIo / ioCap : 0, gpuFrac = gpuCap > 0 ? qGpu / gpuCap : 0;
  const ioBar = $("qs-io-bar"), gpuBar = $("qs-gpu-bar");
  if (ioBar) { ioBar.style.width = Math.min(100, ioFrac * 100).toFixed(1) + "%"; ioBar.className = ioFrac > 0.9 ? "error" : ioFrac > 0.7 ? "warn" : ""; }
  if (gpuBar) { gpuBar.style.width = Math.min(100, gpuFrac * 100).toFixed(1) + "%"; gpuBar.className = gpuFrac > 0.9 ? "error" : gpuFrac > 0.7 ? "warn" : ""; }
  $("qs-io").textContent = qIo + " / " + ioCap;
  $("qs-gpu").textContent = qGpu + " / " + gpuCap;
  let bottleneck = "—";
  if (qIo > 0 || qGpu > 0) bottleneck = gpuFrac >= ioFrac ? "gpu" : "io";
  $("rq-queue").textContent = "· queue io " + qIo + " · gpu " + qGpu + (bottleneck !== "—" ? " · bottleneck " + bottleneck : "");

  if (ledgerPaused) return;
  const rr = m.req_ledger || [];
  let rows = rr;
  if (ledgerFilter !== "all") rows = rr.filter((r) => r.o === ledgerFilter);
  if (!ledgerSortDesc) rows = rows.slice().reverse();
  const f1 = (v) => (typeof v === "number" && v > 0) ? v.toFixed(1) : "—";
  const sig = rr.length + ":" + ledgerFilter + ":" + ledgerSortDesc + ":" + (rr[0] ? rr[0].id + "," + rr[0].t : "");
  $("ledger-count").textContent = rows.length + " shown";
  if (sig === lastLedgerSig) return;
  lastLedgerSig = sig;
  $("ledger-body").innerHTML = rows.map((r) => {
    const t = new Date(r.t * 1000).toLocaleTimeString("en-US", { hour12: false });
    const out = r.o === "o" ? "ok" : r.o === "c" ? "cxl" : "err";
    const fClass = r.f === "error" ? "f-err" : (r.f === "cancelled" || r.f === "length" ? "f-warn" : "");
    const errCell = r.e ? '<span class="err-reason">' + escapeHtml(r.e) + "</span>" : "";
    return "<tr><td>" + t + '</td><td class="mut">' + String(r.id) + "</td>" +
      '<td><span class="out ' + r.o + '">' + out + "</span></td>" +
      '<td class="num">' + fmt(r.p) + '</td><td class="num">' + fmt(r.c) + '</td><td class="num">' + fmt(r.g) + "</td>" +
      '<td class="num">' + (r.pf >= 0 ? r.pf.toFixed(2) : "—") + '</td><td class="num">' + f1(r.pft) + "</td>" +
      '<td class="num">' + (r.dc >= 0 ? r.dc.toFixed(2) : "—") + '</td><td class="num">' + f1(r.dct) + "</td>" +
      '<td class="num">' + (r.tt >= 0 ? r.tt.toFixed(2) : "—") + "</td>" +
      '<td class="' + fClass + '">' + r.f + errCell + "</td></tr>";
  }).join("");
}

)EXTDASH" R"EXTDASH(
function renderHw(m) {
  const hw = m.hw;
  $("hw-none").hidden = !!hw;
  $("hw-cards").hidden = !hw;
  if (!hw) return;
  const num = (v, dec) => (typeof v === "number" && isFinite(v)) ? v.toFixed(dec) : "n/a";
  $("hw-name").textContent = hw.name || "GPU";

  const tempEl = $("hw-temp");
  if (typeof hw.temp_c === "number" && isFinite(hw.temp_c)) {
    tempEl.textContent = "temp " + hw.temp_c.toFixed(0) + "°C";
    tempEl.style.color = hw.temp_c >= 90 ? "var(--error)" : hw.temp_c >= 80 ? "var(--warn)" : "";
  } else {
    tempEl.textContent = "temp n/a";
    tempEl.style.color = "var(--dim)";
  }

  const throttle = hw.throttle || "";
  $("hw-throttle").textContent = throttle ? "throttle: " + throttle : "throttle: none";
  $("hw-throttle").style.color = /thermal|power/i.test(throttle) ? "var(--warn)" : "";
  $("hw-pstate-age").textContent = ((typeof hw.pstate === "number") ? "P" + hw.pstate : "P-state n/a") +
    " · telemetry " + num(hw.age_s, 1) + "s old";

  $("hw-power").textContent = num(hw.power_w, 0);
  const pfrac = hw.power_limit_w > 0 ? hw.power_w / hw.power_limit_w : 0;
  const pbar = $("hw-power-bar");
  pbar.style.width = Math.min(100, pfrac * 100).toFixed(1) + "%";
  pbar.className = pfrac > 0.9 ? "error" : pfrac > 0.7 ? "warn" : "";
  $("hw-power-sub").textContent = hw.power_limit_w > 0 ? "limit " + hw.power_limit_w.toFixed(0) + " W" : "limit unknown";
  $("hw-util").textContent = hw.util_gpu;
  $("hw-util-bar").style.width = hw.util_gpu + "%";
  $("hw-util-sub").textContent = "util " + hw.util_gpu + "%";
  const gib = (b) => (b / (1024 * 1024 * 1024)).toFixed(1);
  $("hw-vram").textContent = gib(hw.vram_used);
  $("hw-vram-max").textContent = gib(hw.vram_total);
  const vfrac = hw.vram_total > 0 ? hw.vram_used / hw.vram_total : 0;
  const vbar = $("hw-vram-bar");
  vbar.style.width = Math.min(100, vfrac * 100).toFixed(1) + "%";
  vbar.className = vfrac > 0.9 ? "error" : vfrac > 0.7 ? "warn" : "";
  $("hw-vram-sub").textContent = gib(hw.vram_free) + " GiB free";
  $("hw-mem").textContent = hw.util_mem;
  $("hw-mem-bar").style.width = hw.util_mem + "%";

  if (typeof hw.fan_pct === "number" && isFinite(hw.fan_pct)) {
    $("hw-fan").textContent = hw.fan_pct;
    $("hw-fan-bar").style.width = hw.fan_pct + "%";
  } else {
    $("hw-fan").textContent = "n/a";
    $("hw-fan-bar").style.width = "0%";
  }
}

function render(m) {
  lastMetrics = m;
  const status = m.status || "unknown";
  const pill = $("status-pill");
  const cudaBad = m.cuda_healthy === false;
  pill.className = "pill " + (cudaBad || status === "error" ? "error" : status === "awake" ? "ok" : "warn");
  $("status-text").textContent = cudaBad ? "CUDA ERROR" : status === "awake" ? "AWAKE" : status === "sleeping" ? "SLEEPING" : status === "error" ? "ERROR" : status.toUpperCase();
  $("model").textContent = m.model || "—";
  const cudaErrRaw = m.cuda_error || "";
  const cudaErr = cudaErrRaw.length > 80 ? cudaErrRaw.slice(0, 80) + "…" : cudaErrRaw;
  $("cuda-state").textContent = m.cuda_healthy === undefined ? "" : (m.cuda_healthy ? "cuda: healthy" : "cuda: UNHEALTHY" + (cudaErr ? " — " + cudaErr : ""));
  $("cuda-state").style.color = cudaBad ? "var(--error)" : "var(--dim)";

  const now = performance.now();
  if (prevTok !== null && m.tokens_processed >= prevTok && now > prevT) {
    lastTps = (m.tokens_processed - prevTok) / ((now - prevT) / 1000);
    if (lastTps > 0) { tpsHist.push(lastTps); if (tpsHist.length > 90) tpsHist.shift(); }
  }
  const qNow = m.queue || {};
  if (status === "awake" && ((qNow.io || 0) + (qNow.gpu || 0)) > 0 && prevTok !== null && m.tokens_processed === prevTok) stallPolls++;
  else stallPolls = 0;
  prevTok = m.tokens_processed; prevT = now;
  const rr0 = (m.req_ledger || [])[0] || null;
  const idle = (lastTps === null || lastTps === 0) && rr0 && rr0.dct > 0;
  $("tps").textContent = !idle && lastTps !== null ? lastTps.toFixed(1) : (idle ? rr0.dct.toFixed(1) : "—");
  if (idle) $("tps-range").textContent = "last req";
  else if (tpsHist.length) $("tps-range").textContent = "range " + Math.min(...tpsHist).toFixed(0) + "–" + Math.max(...tpsHist).toFixed(0) + " tok/s";
  drawSpark();

  const pf = m.prefill || {};
  const pfTps = pf.pf_tps_ewma > 0 ? pf.pf_tps_ewma : (rr0 && rr0.pft > 0 ? rr0.pft : null);
  $("pf-tps2").textContent = pfTps === null ? "—" : pfTps.toFixed(1);
  $("pf-tps2-sub").textContent = pfTps === null ? "no request yet"
    : pf.pf_tps_ewma > 0 ? "max " + (pf.pf_tps_max > 0 ? pf.pf_tps_max.toFixed(0) : "—") + " tok/s" : "last req";
  if (pfTps !== null) { pfHist.push(pfTps); if (pfHist.length > 90) pfHist.shift(); }
  drawLineSpark("spark-pf-line", pfHist);
  const ttft = pf.ttft_ewma > 0 ? pf.ttft_ewma : (rr0 && rr0.tt >= 0 ? rr0.tt : null);
  $("ttft2").textContent = ttft === null ? "—" : ttft.toFixed(2);
  $("ttft2-sub").textContent = ttft === null ? "no request yet"
    : pf.ttft_ewma > 0 ? "max " + (pf.ttft_max > 0 ? pf.ttft_max.toFixed(2) : "—") + " s" : "last req";
  if (ttft !== null) { ttftHist.push(ttft); if (ttftHist.length > 90) ttftHist.shift(); }
  drawLineSpark("spark-ttft-line", ttftHist);

  $("requests").textContent = fmt(m.requests_total);
  const q = m.queue || {};
  $("req-sub").textContent = "admissions · queue io " + (q.io || 0) + " · gpu " + (q.gpu || 0);
  $("tokens").textContent = fmt(m.tokens_processed);

  const rc = m.radix_prefix_cache || {};
  const cap = m.capabilities || {};
  const capPages = cap.kv_vram_cap_pages || 0;
  const pageTok = cap.kv_page_tokens || 1024;
  const ctxDenom = capPages > 0 ? capPages * pageTok : (m.max_ctx || 0);
  if (ctxDenom) {
    $("ctx-pos").textContent = fmt(m.current_pos);
    $("ctx-max").textContent = fmt(ctxDenom);
    const frac = m.current_pos / ctxDenom;
    const bar = $("ctx-bar");
    bar.style.width = Math.min(100, frac * 100).toFixed(1) + "%";
    bar.className = frac > 0.9 ? "error" : frac > 0.7 ? "warn" : "";
    $("ctx-sub").textContent = pct(frac) + (capPages > 0 ? " of KV VRAM cap" : " of max context");
  }
  $("kv-spill").textContent = fmt(m.kv_spill_pages);
  $("kv-spill").parentElement.querySelector(".value").style.color = m.kv_spill_pages > 0 ? "var(--warn)" : "";
  $("kv-pct").textContent = capPages > 0 ? (100 * m.kv_spill_pages / capPages).toFixed(1) + "% of VRAM KV cap" : "—";

  const kvFrac = ctxDenom > 0 ? m.current_pos / ctxDenom : 0;
  const spillFrac = capPages > 0 ? m.kv_spill_pages / capPages : 0;
  const diskFrac = (rc.disk_enabled && rc.disk_budget_mib > 0) ? rc.disk_mib / rc.disk_budget_mib : 0;
  const mpSet = (barId, valId, frac, text) => {
    const bar = $(barId);
    if (bar) { bar.style.width = Math.min(100, frac * 100).toFixed(1) + "%"; bar.className = frac > 0.9 ? "error" : frac > 0.7 ? "warn" : ""; }
    $(valId).textContent = text;
  };
  mpSet("mp-kv-bar", "mp-kv", kvFrac, fmt(m.current_pos) + " / " + fmt(ctxDenom) + " tok");
  mpSet("mp-spill-bar", "mp-spill", spillFrac, fmt(m.kv_spill_pages) + " pg" + (capPages > 0 ? " / " + fmt(capPages) : ""));
  mpSet("mp-disk-bar", "mp-disk", diskFrac, rc.disk_enabled ? ((rc.disk_mib !== undefined ? rc.disk_mib.toFixed(0) : "?") + " / " + (rc.disk_budget_mib !== undefined ? rc.disk_budget_mib.toFixed(0) : "?") + " MiB") : "off");

  const hr = m.prefix_cache_hit_ratio;
  setRing("ring-prefix", hr);
  $("prefix-hit").textContent = pct(hr);
  $("prefix-hm").textContent = fmt(rc.hits) + " / " + fmt(rc.misses);
  $("prefix-saved").textContent = fmt(rc.tokens_saved) + " tok";
  $("prefix-diskhits").textContent = fmt(rc.disk_hits) + " / " + fmt(rc.disk_saves);
  $("prefix-evict").textContent = fmt(rc.evictions);
  $("prefix-disk").textContent = rc.disk_enabled
    ? (rc.disk_mib !== undefined ? rc.disk_mib.toFixed(0) : "?") + " / " + (rc.disk_budget_mib !== undefined ? rc.disk_budget_mib.toFixed(0) : "?") + " MiB"
    : "off";

  const ec = m.expert_cache || {};
  const ehr = ec.decode_hit_rate_pct !== undefined ? ec.decode_hit_rate_pct / 100 : null;
  setRing("ring-expert", ehr);
  $("expert-hit").textContent = pct(ehr);
  $("expert-hm").textContent = fmt(ec.hits) + " / " + fmt(ec.misses);
  $("expert-dec").textContent = fmt(ec.decode_hits) + " / " + fmt(ec.decode_misses);
  $("expert-dec-hr").textContent = ec.hit_rate_pct !== undefined ? ec.hit_rate_pct.toFixed(1) + "%" : "—";
  $("expert-slots").textContent = m.active_expert_slots !== undefined ? fmt(m.active_expert_slots) : "—";
  $("expert-pin").textContent = (m.host_pin_ratio !== undefined && m.host_pin_ratio !== null) ? pct(m.host_pin_ratio) : "—";

  const sp = m.speculative || {};
  $("spec-enabled").textContent = sp.enabled ? "DFlash2 active" : "disabled";
  $("spec-enabled").className = "v " + (sp.enabled ? "good" : "");
  $("spec-rounds").textContent = fmt(sp.rounds);
  $("spec-acc").textContent = fmt(sp.drafted) + " → " + fmt(sp.accepted);
  $("spec-rate").textContent = sp.drafted > 0 ? (100 * sp.accepted / sp.drafted).toFixed(1) + "%" : "—";
  $("spec-al").textContent = sp.avg_tokens_per_round !== undefined ? sp.avg_tokens_per_round.toFixed(2) : "—";
  $("spec-waste").textContent = sp.rounds > 0 ? ((sp.drafted - sp.accepted) / sp.rounds).toFixed(1) : "—";
  $("spec-bwins").textContent = fmt(sp.branch_b_wins);
  $("spec-grammar").textContent = fmt(sp.grammar_forced_tokens);

  evictDelta = 0; rejectedDelta = 0; erroredDelta = 0; decodeMissRate = null;
  if (prevSnap) {
    const dph = (rc.hits || 0) - prevSnap.ph, dpm = (rc.misses || 0) - prevSnap.pm;
    $("prefix-win").textContent = (dph + dpm) > 0 ? (100 * dph / (dph + dpm)).toFixed(1) + "%" : "—";
    const deh = (ec.hits || 0) - prevSnap.eh, dem = (ec.misses || 0) - prevSnap.em;
    $("expert-win").textContent = (deh + dem) > 0 ? (100 * deh / (deh + dem)).toFixed(1) + "%" : "—";
    const sd = (sp.drafted || 0) - prevSnap.sd, sa = (sp.accepted || 0) - prevSnap.sa;
    $("spec-win").textContent = sd > 0 ? (100 * sa / sd).toFixed(1) + "%" : "—";
    evictDelta = (rc.evictions || 0) - prevSnap.ev;
    rejectedDelta = (pf.rejected || 0) - (prevSnap.rej || 0);
    erroredDelta = (pf.errored || 0) - (prevSnap.err || 0);
    const ddh = (ec.decode_hits || 0) - (prevSnap.ddh || 0);
    const ddm = (ec.decode_misses || 0) - (prevSnap.ddm || 0);
    decodeMissRate = (ddh + ddm) > 0 ? ddm / (ddh + ddm) : null;
    const dSpill = (m.kv_spill_pages || 0) - prevSnap.spill;
    $("kv-sub").textContent = "Δ per poll: " + (dSpill >= 0 ? "+" + dSpill : String(dSpill)) + " pages";
  }
  prevSnap = { ph: rc.hits || 0, pm: rc.misses || 0, eh: ec.hits || 0, em: ec.misses || 0,
               sd: sp.drafted || 0, sa: sp.accepted || 0, ev: rc.evictions || 0, spill: m.kv_spill_pages || 0,
               rej: pf.rejected || 0, err: pf.errored || 0, ddh: ec.decode_hits || 0, ddm: ec.decode_misses || 0 };

  if (!$("tab-prefill").hidden) renderPrefill(m);
  if (!$("tab-requests").hidden) renderRequests(m);
  if (!$("tab-hw").hidden) renderHw(m);

  renderAlerts(m);
  lastOk = Date.now();
  $("updated").textContent = new Date().toLocaleTimeString();
  $("live").className = "live";
  $("live-text").textContent = "live";
}

function renderUnreachable(err) {
  const aborted = err && err.name === "AbortError";
  $("status-pill").className = "pill error";
  $("status-text").textContent = "UNREACHABLE";
  $("live").className = "live dead";
  $("live-text").textContent = "no data";
  const reason = aborted ? "no response within 4 s" : String(err && err.message ? err.message : err);
  $("alerts").innerHTML = '<div class="alert error"><span class="tag">ERR</span><span>Cannot reach /metrics: ' +
    reason + " — is the server still starting, or did it exit?</span></div>";
  $("updated").textContent = lastOk ? "last good " + new Date(lastOk).toLocaleTimeString() + " · failed " + new Date().toLocaleTimeString() : new Date().toLocaleTimeString();
}

async function tick() {
  const ctrl = new AbortController();
  const timer = setTimeout(() => ctrl.abort(), 4000);
  try {
    const res = await fetch("/metrics", { cache: "no-store", signal: ctrl.signal });
    const body = await res.text();
    let m;
    try { m = JSON.parse(body); } catch (e) { m = { status: "error", error: "malformed /metrics payload" }; }
    if (!res.ok && m.status !== "error") m = Object.assign({ status: "error", error: "HTTP " + res.status }, m);
    render(m);
  } catch (err) {
    renderUnreachable(err);
  } finally {
    clearTimeout(timer);
  }
  setTimeout(tick, 1000);
}
tick();
</script>
</body>
</html>
)EXTDASH";

}  // namespace extensa::server