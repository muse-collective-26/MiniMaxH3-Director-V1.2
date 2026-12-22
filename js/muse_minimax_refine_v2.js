const { app } = window.comfyAPI.app;


function hideWidget(w) {
  if (!w) return;
  w.hidden = true;
  if (!w.options) w.options = {};
  w.options.hidden = true;
  if (!window.LiteGraph || !window.LiteGraph.vueNodesMode) {
    w.computeSize = () => [0, -4];
    w.draw = () => {};
  }
  if (w.element) w.element.style.display = "none";
}

function lockControlAfterGenerate(node) {
  const w = (node.widgets || []).find((w) => w.name === "control_after_generate");
  if (!w) return;
  w.value = "fixed";
  hideWidget(w);
}

function hideInheritedWidgets(node, nodeName) {
  if (nodeName !== "MuseMinimaxRefineV2") return;
  const inheritedOrLegacy = new Set([
    "seed", "steps", "two_stage_first_pass_steps", "timeline_data",
  ]);
  for (const widget of node.widgets || []) {
    if (inheritedOrLegacy.has(widget.name)) hideWidget(widget);
  }
}

function buildCandidateSelector(node, widget) {
  const wrap = document.createElement("div");
  wrap.style.display = "flex";
  wrap.style.gap = "6px";
  wrap.style.padding = "4px 0";
  wrap.style.justifyContent = "center";

  const label = document.createElement("div");
  label.textContent = "Candidate";
  label.style.cssText = "color:#bbb;font-size:11px;display:flex;align-items:center;margin-right:4px;";
  wrap.appendChild(label);

  const buttons = [];
  const refresh = () => {
    buttons.forEach((b, i) => {
      const active = Number(widget.value) === i + 1;
      b.style.background = active ? "#4F8EF7" : "#2a2a2a";
      b.style.color = active ? "#fff" : "#ccc";
      b.style.borderColor = active ? "#4F8EF7" : "rgba(255,255,255,0.22)";
    });
  };

  for (let i = 1; i <= 4; i++) {
    const btn = document.createElement("button");
    btn.textContent = String(i);
    btn.type = "button";
    btn.style.cssText =
      "width:28px;height:28px;border-radius:6px;border:1px solid rgba(255,255,255,0.22);" +
      "cursor:pointer;font-size:13px;font-weight:600;";
    btn.addEventListener("click", (e) => {
      e.stopPropagation();
      widget.value = Number(widget.value) === i ? 0 : i;
      if (widget.callback) widget.callback(widget.value);
      node.setDirtyCanvas(true, true);
      refresh();
    });
    buttons.push(btn);
    wrap.appendChild(btn);
  }

  refresh();
  return { container: wrap, refresh };
}

const REFINE_NODE_NAMES = ["MuseMinimaxRefineV2"];

app.registerExtension({
  name: "Muse.MinimaxRefineV2",
  async beforeRegisterNodeDef(nodeType, nodeData) {
    if (!REFINE_NODE_NAMES.includes(nodeData.name)) return;

    const onNodeCreated = nodeType.prototype.onNodeCreated;
    nodeType.prototype.onNodeCreated = function () {
      const r = onNodeCreated ? onNodeCreated.apply(this, arguments) : undefined;

      const candidateWidget = (this.widgets || []).find((w) => w.name === "candidate");
      if (candidateWidget) {
        hideWidget(candidateWidget);
        const { container, refresh } = buildCandidateSelector(this, candidateWidget);
        this._museRefineRefresh = refresh;
        this.addDOMWidget("mmr_candidate_ui", "mmr_candidate_ui", container, {
          serialize: false,
          hideOnZoom: false,
        });
      }
      lockControlAfterGenerate(this);
      hideInheritedWidgets(this, nodeData.name);

      return r;
    };

    const onConfigure = nodeType.prototype.onConfigure;
    nodeType.prototype.onConfigure = function () {
      const r = onConfigure ? onConfigure.apply(this, arguments) : undefined;
      if (this._museRefineRefresh) this._museRefineRefresh();
      lockControlAfterGenerate(this);
      hideInheritedWidgets(this, nodeData.name);
      return r;
    };
  },
});
