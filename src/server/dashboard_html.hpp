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
    --text:#f0f0ee; --muted:#8c8c8a; --dim:#585856;
    --accent:#c8505a; --accent-dim:#6e2a31;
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
  .pill.ok{color:var(--accent);border-color:var(--accent-dim)}
  .pill.ok .dot{background:var(--accent);box-shadow:0 0 8px var(--accent)}
  .pill.warn{color:var(--warn);border-color:#6b5527}
  .pill.warn .dot{background:var(--warn)}
  .pill.error{color:var(--error);border-color:#6b2f34}
  .pill.error .dot{background:var(--error);box-shadow:0 0 8px var(--error)}
  .live{display:flex;align-items:center;gap:7px;color:var(--muted);font-family:var(--mono);font-size:11px;letter-spacing:.1em;text-transform:uppercase}
  .live .dot{width:6px;height:6px;border-radius:50%;background:var(--accent);animation:pulse 1.6s ease-in-out infinite}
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
  .alert.ok .tag{background:rgba(200,80,90,.12);color:var(--accent)}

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
  .row .v.good{font-weight:600}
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

  .hw-empty{display:flex;flex-direction:column;align-items:center;justify-content:center;gap:10px;padding:48px 20px;text-align:center}
  .hw-empty .glyph{font-family:var(--mono);font-size:34px;color:var(--dim)}
  .hw-empty .msg{color:var(--muted);font-family:var(--mono);font-size:12px;letter-spacing:.04em}

  footer{padding:11px 24px;border-top:1px solid var(--border);color:var(--muted);font-size:11.5px;display:flex;gap:22px;align-items:center;background:var(--panel);font-family:var(--mono)}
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

<nav class="tabs">
  <button data-tab="overview" class="active">Overview</button>
  <button data-tab="prefill">Prefill</button>
  <button data-tab="requests">Requests</button>
  <button data-tab="hw">Hardware</button>
</nav>

<main>
  <section id="tab-overview" class="tabpage">
  <section id="alerts"></section>

  <section class="kpis kpis-3">
    <div class="card hero framed">
      <div class="label">Decode throughput</div>
      <div class="value"><span id="tps">—</span> <small>tok/s</small></div>
      <div class="sub" id="tps-range">—</div>
      <svg class="spark" id="spark" viewBox="0 0 240 44" preserveAspectRatio="none">
        <line class="base" x1="0" y1="40" x2="240" y2="40"></line>
        <polygon class="area" id="spark-area" points=""></polygon>
        <polyline class="line" id="spark-line" points=""></polyline>
      </svg>
    </div>
    <div class="card">
      <div class="label">Prefill throughput</div>
      <div class="value"><span id="pf-tps2">—</span> <small>tok/s</small></div>
      <div class="sub" id="pf-tps2-sub">no request yet</div>
      <svg class="spark" id="spark-pf" viewBox="0 0 240 44" preserveAspectRatio="none">
        <line class="base" x1="0" y1="40" x2="240" y2="40"></line>
        <polyline class="line alt" id="spark-pf-line" points=""></polyline>
      </svg>
    </div>
    <div class="card">
      <div class="label">Time to first token</div>
      <div class="value"><span id="ttft2">—</span> <small>s</small></div>
      <div class="sub" id="ttft2-sub">no request yet</div>
      <svg class="spark" id="spark-ttft" viewBox="0 0 240 44" preserveAspectRatio="none">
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

  <section class="panels">
    <div class="panel framed">
      <h2>Prefix cache</h2>
      <div class="ring-wrap">
        <svg class="ring" width="96" height="96" viewBox="0 0 72 72">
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
        <svg class="ring" width="96" height="96" viewBox="0 0 72 72">
          <circle class="track" cx="36" cy="36" r="30" fill="none" stroke-width="6"></circle>
          <circle class="fill" id="ring-expert" cx="36" cy="36" r="30" fill="none" stroke-width="6"
                  stroke-dasharray="188.5" stroke-dashoffset="188.5" stroke-linecap="round"></circle>
        </svg>
        <div>
          <div class="ring-label" id="expert-hit">—</div>
          <div class="ring-sub">hit ratio</div>
        </div>
      </div>
      <div class="row"><span class="k">Hits / misses</span><span class="v" id="expert-hm">—</span></div>
      <div class="row"><span class="k">Decode hits</span><span class="v" id="expert-dec">—</span></div>
      <div class="row"><span class="k">Decode hit ratio</span><span class="v" id="expert-dec-hr">—</span></div>
      <div class="row"><span class="k">Windowed hit ratio</span><span class="v" id="expert-win">—</span></div>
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

  <section id="tab-prefill" class="tabpage" hidden>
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

  <section id="tab-requests" class="tabpage" hidden>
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
        <div class="ledger-wrap">
          <table class="ledger">
            <thead>
              <tr>
                <th>time</th><th>id</th><th>out</th><th class="num">prompt</th><th class="num">cached</th>
                <th class="num">gen</th><th class="num">pf tok/s</th><th class="num">dec tok/s</th>
                <th class="num">ttft s</th><th>finish</th>
              </tr>
            </thead>
            <tbody id="ledger-body"></tbody>
          </table>
        </div>
      </div>
    </section>
  </section>

  <section id="tab-hw" class="tabpage" hidden>
    <section class="panel framed hw-empty" id="hw-none" hidden>
      <div class="glyph">—</div>
      <div class="msg">NVML unavailable on this host · no GPU telemetry</div>
    </section>
    <section class="kpis kpis-3" id="hw-cards">
      <div class="card">
        <div class="label">GPU</div>
        <div class="value sm" id="hw-name">—</div>
        <div class="sub" id="hw-temp">—</div>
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

const TAB_RENDER = { prefill: renderPrefill, requests: renderRequests, hw: renderHw };
document.querySelectorAll(".tabs button").forEach((b) => b.addEventListener("click", () => {
  document.querySelectorAll(".tabs button").forEach((x) => x.classList.toggle("active", x === b));
  for (const t of ["overview", "prefill", "requests", "hw"]) $("tab-" + t).hidden = t !== b.dataset.tab;
  const fn = TAB_RENDER[b.dataset.tab];
  if (fn && lastMetrics) fn(lastMetrics);
}));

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
  if (status === "error" || m.cuda_healthy === false) {
    alerts.push(["error", "ERROR", m.error || "CUDA unhealthy — engine teardown failed; /metrics returns 503"]);
  } else if (status === "sleeping") {
    alerts.push(["warn", "SLEEP", "Engine asleep — idle sleep released VRAM; weights reload on the next inference request"]);
  }
  if (m.kv_spill_pages > 0) alerts.push(["warn", "KV", m.kv_spill_pages + " KV page(s) spilled to host RAM / NVMe — decode is paying spill I/O"]);
  const cap = m.capabilities || {};
  const ctxDenom = cap.kv_vram_cap_pages > 0 ? cap.kv_vram_cap_pages * (cap.kv_page_tokens || 1024) : (m.max_ctx || 0);
  if (ctxDenom > 0 && m.current_pos / ctxDenom > 0.9) {
    alerts.push(["warn", "CTX", "Context usage above 90% of KV capacity (" + fmt(m.current_pos) + " / " + fmt(ctxDenom) + " tokens)"]);
  }
  const rc = m.radix_prefix_cache || {};
  if (rc.disk_corrupt_deleted > 0) alerts.push(["warn", "DISK", rc.disk_corrupt_deleted + " corrupt disk-cache page(s) detected and deleted"]);
  if (rc.disk_skipped_low_space > 0) alerts.push(["warn", "DISK", rc.disk_skipped_low_space + " disk-cache write(s) skipped — low free space"]);
  if (rc.disk_enabled && rc.disk_budget_mib > 0 && rc.disk_mib / rc.disk_budget_mib > 0.9) {
    alerts.push(["warn", "DISK", "Disk cache above 90% of budget (" + rc.disk_mib.toFixed(0) + " / " + rc.disk_budget_mib.toFixed(0) + " MiB) — evictions imminent"]);
  }
  if (evictDelta > 5) alerts.push(["warn", "CACHE", "Eviction storm: " + evictDelta + " prefix-cache evictions in the last poll"]);
  if (alerts.length === 0) alerts.push(["ok", "OK", "No active warnings"]);
  $("alerts").innerHTML = alerts.map(a =>
    '<div class="alert ' + a[0] + '"><span class="tag">' + a[1] + "</span><span>" + a[2] + "</span></div>").join("");
}

function renderPrefill(m) {
  const pf = m.prefill || {};
  const f1 = (v) => (typeof v === "number" && v > 0) ? v.toFixed(1) : "—";
  const f2 = (v) => (typeof v === "number" && v > 0) ? v.toFixed(2) : "—";
  $("pf-tps").textContent = f1(pf.pf_tps_ewma);
  $("pf-tps-sub").textContent = "max " + f1(pf.pf_tps_max) + " tok/s · EWMA";
  $("ttft").textContent = f2(pf.ttft_ewma);
  $("ttft-sub").textContent = "max " + f2(pf.ttft_max) + " s";
  $("pf-sec").textContent = f2(pf.pf_sec_ewma);
  $("pf-sec-sub").textContent = "max " + f2(pf.pf_sec_max) + " s";
  $("dec-tps").textContent = f1(pf.dec_tps_ewma);
  $("dec-tps-sub").textContent = "max " + f1(pf.dec_tps_max) + " tok/s";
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
  $("rq-queue").textContent = "· queue io " + (q.io || 0) + " · gpu " + (q.gpu || 0);
  const rr = m.req_ledger || [];
  const f1 = (v) => (typeof v === "number" && v > 0) ? v.toFixed(1) : "—";
  $("ledger-body").innerHTML = rr.map((r) => {
    const t = new Date(r.t * 1000).toLocaleTimeString("en-US", { hour12: false });
    const out = r.o === "o" ? "ok" : r.o === "c" ? "cxl" : "err";
    return "<tr><td>" + t + '</td><td class="mut">' + String(r.id).slice(-10) + "</td>" +
      '<td><span class="out ' + r.o + '">' + out + "</span></td>" +
      '<td class="num">' + fmt(r.p) + '</td><td class="num">' + fmt(r.c) + '</td><td class="num">' + fmt(r.g) + "</td>" +
      '<td class="num">' + f1(r.pft) + '</td><td class="num">' + f1(r.dct) + '</td>' +
      '<td class="num">' + (r.tt >= 0 ? r.tt.toFixed(2) : "—") + "</td>" +
      '<td class="mut">' + r.f + "</td></tr>";
  }).join("");
}

function renderHw(m) {
  const hw = m.hw;
  $("hw-none").hidden = !!hw;
  $("hw-cards").hidden = !hw;
  if (!hw) return;
  $("hw-name").textContent = hw.name || "GPU";
  $("hw-temp").textContent = "temp " + hw.temp_c.toFixed(0) + "°C";
  $("hw-power").textContent = hw.power_w.toFixed(0);
  const pfrac = hw.power_limit_w > 0 ? hw.power_w / hw.power_limit_w : 0;
  $("hw-power-bar").style.width = Math.min(100, pfrac * 100).toFixed(1) + "%";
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
  $("hw-fan").textContent = hw.fan_pct;
  $("hw-fan-bar").style.width = hw.fan_pct + "%";
}

function render(m) {
  lastMetrics = m;
  const status = m.status || "unknown";
  const pill = $("status-pill");
  pill.className = "pill " + (status === "awake" ? "ok" : status === "error" ? "error" : "warn");
  $("status-text").textContent = status === "awake" ? "AWAKE" : status === "sleeping" ? "SLEEPING" : status === "error" ? "ERROR" : status.toUpperCase();
  $("model").textContent = m.model || "—";
  $("cuda-state").textContent = m.cuda_healthy === undefined ? "" : (m.cuda_healthy ? "cuda: healthy" : "cuda: UNHEALTHY");
  $("cuda-state").style.color = m.cuda_healthy === false ? "var(--error)" : "var(--dim)";

  const now = performance.now();
  if (prevTok !== null && m.tokens_processed >= prevTok && now > prevT) {
    lastTps = (m.tokens_processed - prevTok) / ((now - prevT) / 1000);
    if (lastTps > 0) { tpsHist.push(lastTps); if (tpsHist.length > 90) tpsHist.shift(); }
  }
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
  const ehr = ec.hit_rate_pct !== undefined ? ec.hit_rate_pct / 100 : null;
  setRing("ring-expert", ehr);
  $("expert-hit").textContent = pct(ehr);
  $("expert-hm").textContent = fmt(ec.hits) + " / " + fmt(ec.misses);
  $("expert-dec").textContent = fmt(ec.decode_hits) + " / " + fmt(ec.decode_misses);
  $("expert-dec-hr").textContent = ec.decode_hit_rate_pct !== undefined ? ec.decode_hit_rate_pct.toFixed(1) + "%" : "—";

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

  evictDelta = 0;
  if (prevSnap) {
    const dph = (rc.hits || 0) - prevSnap.ph, dpm = (rc.misses || 0) - prevSnap.pm;
    $("prefix-win").textContent = (dph + dpm) > 0 ? (100 * dph / (dph + dpm)).toFixed(1) + "%" : "—";
    const deh = (ec.hits || 0) - prevSnap.eh, dem = (ec.misses || 0) - prevSnap.em;
    $("expert-win").textContent = (deh + dem) > 0 ? (100 * deh / (deh + dem)).toFixed(1) + "%" : "—";
    const sd = (sp.drafted || 0) - prevSnap.sd, sa = (sp.accepted || 0) - prevSnap.sa;
    $("spec-win").textContent = sd > 0 ? (100 * sa / sd).toFixed(1) + "%" : "—";
    evictDelta = (rc.evictions || 0) - prevSnap.ev;
    const dSpill = (m.kv_spill_pages || 0) - prevSnap.spill;
    $("kv-sub").textContent = "Δ per poll: " + (dSpill >= 0 ? "+" + dSpill : String(dSpill)) + " pages";
  }
  prevSnap = { ph: rc.hits || 0, pm: rc.misses || 0, eh: ec.hits || 0, em: ec.misses || 0,
               sd: sp.drafted || 0, sa: sp.accepted || 0, ev: rc.evictions || 0, spill: m.kv_spill_pages || 0 };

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
  $("status-pill").className = "pill error";
  $("status-text").textContent = "UNREACHABLE";
  $("live").className = "live dead";
  $("live-text").textContent = "no data";
  $("alerts").innerHTML = '<div class="alert error"><span class="tag">ERR</span><span>Cannot reach /metrics: ' +
    String(err && err.message ? err.message : err) + " — is the server still starting, or did it exit?</span></div>";
  $("updated").textContent = new Date().toLocaleTimeString();
}

async function tick() {
  try {
    const res = await fetch("/metrics", { cache: "no-store" });
    const body = await res.text();
    let m;
    try { m = JSON.parse(body); } catch (e) { m = { status: "error", error: "malformed /metrics payload" }; }
    if (!res.ok && m.status !== "error") m = Object.assign({ status: "error", error: "HTTP " + res.status }, m);
    render(m);
  } catch (err) {
    renderUnreachable(err);
  }
  setTimeout(tick, 1000);
}
tick();
</script>
</body>
</html>
)EXTDASH";

}  // namespace extensa::server