const bootstrap = JSON.parse(document.getElementById("bootstrap-data").textContent);
const targetKeys = Object.keys(bootstrap.targets);

const state = {
  target: targetKeys[0],
  forms: {},
  storyObserver: null,
  fadeObserver: null,
  predictionAbort: null,
};

const numericFieldBlueprint = [
  { key: "age", label: "Age", digits: 0 },
  { key: "height_cm", label: "Height (cm)", digits: 0 },
  { key: "weight_kg", label: "Current weight (kg)", digits: 0 },
  { key: "fi", label: "Current frailty index", digits: 2, step: 0.01 },
  { key: "fi_prev", label: "Frailty index, prior wave", digits: 2, step: 0.01 },
  { key: "fi_prev_prev", label: "Frailty index, two waves back", digits: 2, step: 0.01 },
  { key: "previous_weight_kg", label: "Previous weight (kg)", digits: 0 },
];

const SVG_NS = "http://www.w3.org/2000/svg";

function clamp(value, low, high) {
  return Math.max(low, Math.min(high, value));
}

function round(value, digits = 0) {
  const factor = 10 ** digits;
  return Math.round(value * factor) / factor;
}

function formatPercent(value, digits = 1) {
  return `${(value * 100).toFixed(digits)}%`;
}

function formatSignedPercent(value, digits = 1) {
  return `${value >= 0 ? "+" : ""}${(value * 100).toFixed(digits)}%`;
}

function safeModelLabel(value) {
  return value.replace(/\b\w/g, (char) => char.toUpperCase());
}

function createSvgElement(tag, attrs = {}) {
  const element = document.createElementNS(SVG_NS, tag);
  Object.entries(attrs).forEach(([key, value]) => element.setAttribute(key, value));
  return element;
}

function splitLabel(text, maxLength = 16) {
  const words = String(text).split(" ");
  const lines = [];
  let current = "";

  words.forEach((word) => {
    const candidate = current ? `${current} ${word}` : word;
    if (candidate.length > maxLength && current) {
      lines.push(current);
      current = word;
    } else {
      current = candidate;
    }
  });

  if (current) {
    lines.push(current);
  }

  return lines.slice(0, 3);
}

function appendWrappedText(parent, options) {
  const {
    text,
    x,
    y,
    className,
    anchor = "middle",
    lineHeight = 15,
    lines = splitLabel(text),
  } = options;

  const textNode = createSvgElement("text", {
    x,
    y,
    "text-anchor": anchor,
    class: className,
  });

  lines.forEach((line, index) => {
    const span = createSvgElement("tspan", {
      x,
      dy: index === 0 ? 0 : lineHeight,
    });
    span.textContent = line;
    textNode.appendChild(span);
  });

  parent.appendChild(textNode);
  return textNode;
}

function linearScale(domain, range) {
  const [d0, d1] = domain;
  const [r0, r1] = range;
  return (value) => {
    if (d1 === d0) {
      return r0;
    }
    return r0 + ((value - d0) / (d1 - d0)) * (r1 - r0);
  };
}

function inverseLinearScale(range, domain, value) {
  const [r0, r1] = range;
  const [d0, d1] = domain;
  if (r1 === r0) {
    return d0;
  }
  return d0 + ((value - r0) / (r1 - r0)) * (d1 - d0);
}

function createInitialFormState(targetKey, sex = "female") {
  const payload = bootstrap.targets[targetKey];
  const reference = payload.baselineProfiles[sex] || payload.baselineProfiles.all;
  const selectedBinary = {};
  payload.formGroups.forEach((group) => {
    group.fields.forEach((field) => {
      selectedBinary[field.key] = Number(reference[field.key] || 0);
    });
  });

  return {
    sex,
    age: round(reference.age, 0),
    height_cm: round(reference.height * 100, 0),
    weight_kg: round(reference.weight, 0),
    previous_weight_kg: round(reference.weight_prev, 0),
    fi: round(reference.fi, 2),
    fi_prev: round(reference.fi_prev, 2),
    fi_prev_prev: round(reference.fi_prev_prev, 2),
    selected_binary: selectedBinary,
  };
}

function ensureFormState(targetKey) {
  if (!state.forms[targetKey]) {
    state.forms[targetKey] = createInitialFormState(targetKey, "female");
  }
}

function currentTarget() {
  return bootstrap.targets[state.target];
}

function currentFormState() {
  ensureFormState(state.target);
  return state.forms[state.target];
}

function heroCardsForTarget(targetKey) {
  const payload = bootstrap.targets[targetKey];
  return [
    { label: "Best ROC AUC", value: payload.bestMetrics.rocAuc.toFixed(3) },
    { label: "Average Precision", value: payload.bestMetrics.averagePrecision.toFixed(3) },
    { label: "Tuned F1", value: payload.bestMetrics.f1.toFixed(3) },
    { label: "Event Rate", value: formatPercent(payload.eventRate) },
  ];
}

function renderTargetToggle() {
  const container = document.getElementById("targetToggle");
  container.innerHTML = "";

  targetKeys.forEach((targetKey) => {
    const button = document.createElement("button");
    button.type = "button";
    button.textContent = bootstrap.targets[targetKey].title;
    button.className = targetKey === state.target ? "active" : "";
    button.addEventListener("click", () => {
      if (state.target !== targetKey) {
        state.target = targetKey;
        renderAll();
      }
    });
    container.appendChild(button);
  });
}

function renderHero() {
  const target = currentTarget();
  document.getElementById("heroTitle").innerHTML = `Age Atlas<br><span class="hero-focus">${target.title}</span>`;
  document.getElementById("heroDescription").textContent = `${target.description} The experience combines scroll-driven evidence storytelling with live model scoring from the saved HRS experiment bundle.`;

  const metrics = document.getElementById("heroMetrics");
  metrics.innerHTML = "";
  heroCardsForTarget(state.target).forEach((card) => {
    const node = document.createElement("article");
    node.className = "hero-metric";
    node.innerHTML = `<span>${card.label}</span><strong>${card.value}</strong>`;
    metrics.appendChild(node);
  });
}

function renderStoryIntro() {
  const target = currentTarget();
  const intro = target.storyIntro;
  const container = document.getElementById("storyIntro");
  container.innerHTML = `
    <article class="story-intro-copy fade-up">
      <div class="story-step">${intro.eyebrow}</div>
      <h3>${intro.title}</h3>
      <p>${intro.body}</p>
    </article>
    <div class="story-intro-metrics fade-up">
      ${intro.metrics.map((metric) => `
        <div class="mini-metric">
          <span>${metric.label}</span>
          <strong>${metric.value}</strong>
        </div>
      `).join("")}
    </div>
  `;
}

function renderStoryScenes() {
  const target = currentTarget();
  const container = document.getElementById("storyScenes");
  container.innerHTML = "";

  target.storySections.forEach((section, index) => {
    const scene = document.createElement("section");
    scene.className = `story-scene ${index % 2 === 1 ? "invert" : ""}`;
    scene.dataset.chartType = section.chart.type;
    scene.dataset.sceneIndex = String(index);

    scene.innerHTML = `
      <article class="story-copy-card">
        <div class="story-step">${section.step}</div>
        <h3>${section.title}</h3>
        <p>${section.body}</p>
      </article>
      <div class="story-figure-wrap">
        <div class="chart-kicker">Interactive figure</div>
        <div class="chart-card">
          <div class="chart-frame"></div>
          <div class="chart-tooltip"></div>
          <div class="chart-legend"></div>
        </div>
        <p class="chart-caption">${section.caption}</p>
      </div>
    `;

    container.appendChild(scene);
  });

  bindStoryObservers();
}

function bindStoryObservers() {
  if (state.storyObserver) {
    state.storyObserver.disconnect();
  }

  const scenes = document.querySelectorAll(".story-scene");
  state.storyObserver = new IntersectionObserver(
    (entries) => {
      entries.forEach((entry) => {
        if (!entry.isIntersecting) {
          return;
        }
        const scene = entry.target;
        scene.classList.add("is-visible");
        if (!scene.dataset.rendered) {
          const section = currentTarget().storySections[Number(scene.dataset.sceneIndex)];
          renderChart(scene.querySelector(".chart-card"), section.chart);
          scene.dataset.rendered = "true";
        }
      });
    },
    { threshold: 0.35 }
  );

  scenes.forEach((scene) => state.storyObserver.observe(scene));
}

function applyFadeObserver() {
  if (state.fadeObserver) {
    state.fadeObserver.disconnect();
  }

  state.fadeObserver = new IntersectionObserver(
    (entries) => {
      entries.forEach((entry) => {
        if (entry.isIntersecting) {
          entry.target.classList.add("visible");
        }
      });
    },
    { threshold: 0.15 }
  );

  document.querySelectorAll(".fade-up").forEach((node) => state.fadeObserver.observe(node));
}

function renderClosing() {
  const current = currentTarget();
  const alternateKey = targetKeys.find((key) => key !== state.target);
  const alternate = bootstrap.targets[alternateKey];
  const grid = document.getElementById("closingGrid");

  const cards = [
    { label: `${current.title} ROC AUC`, value: current.bestMetrics.rocAuc.toFixed(3) },
    { label: `${current.title} Average Precision`, value: current.bestMetrics.averagePrecision.toFixed(3) },
    { label: `${alternate.title} ROC AUC`, value: alternate.bestMetrics.rocAuc.toFixed(3) },
    { label: "Core Takeaway", value: "Frailty history is necessary, but not sufficient on its own." },
  ];

  grid.innerHTML = cards
    .map((card) => `<article><span>${card.label}</span><strong>${card.value}</strong></article>`)
    .join("");
}

function numericFieldConfig(targetKey) {
  const payload = bootstrap.targets[targetKey];
  const ranges = payload.numericRanges;
  const fiMax = targetKey === "transition_to_frailty" ? 0.24 : 0.7;

  return numericFieldBlueprint.map((field) => {
    if (field.key === "height_cm") {
      return {
        ...field,
        min: Math.round(ranges.height.p05 * 100),
        max: Math.round(ranges.height.p95 * 100),
        step: 1,
      };
    }
    if (field.key === "weight_kg" || field.key === "previous_weight_kg") {
      return {
        ...field,
        min: Math.round(ranges.weight.p05),
        max: Math.round(ranges.weight.p95),
        step: 1,
      };
    }
    if (field.key === "age") {
      return {
        ...field,
        min: Math.round(ranges.age.p05),
        max: Math.round(ranges.age.max),
        step: 1,
      };
    }
    if (field.key === "fi") {
      return { ...field, min: 0, max: fiMax };
    }
    return { ...field, min: 0, max: 0.7 };
  });
}

function renderRiskForm() {
  const form = document.getElementById("riskForm");
  const target = currentTarget();
  const formState = currentFormState();
  const numericFields = numericFieldConfig(state.target);

  form.innerHTML = `
    <section class="form-section">
      <span class="section-tag">Current target</span>
      <h3>${target.title}</h3>
      <p class="microcopy">${target.description}</p>
      <div class="template-row" id="templateButtons"></div>
    </section>
    <section class="form-section">
      <h3>Reference profile</h3>
      <div class="radio-row" id="sexToggle"></div>
    </section>
    <section class="form-section">
      <h3>Core profile inputs</h3>
      <div class="form-grid" id="numericFields"></div>
    </section>
    <section class="form-section">
      <h3>Functional and care burden</h3>
      <p class="microcopy">Binary signals mirror the project’s grouped deficit composition view.</p>
      <div id="binaryGroups" class="binary-groups"></div>
    </section>
    <section class="controls-actions">
      <button type="button" class="button" id="scoreProfileButton">Score this profile</button>
      <button type="button" class="button subtle" id="resetTargetButton">Reset current target</button>
    </section>
  `;

  const templateButtons = document.getElementById("templateButtons");
  ["female", "male"].forEach((sex) => {
    const button = document.createElement("button");
    button.type = "button";
    button.textContent = `${sex.charAt(0).toUpperCase() + sex.slice(1)} reference`;
    button.className = formState.sex === sex ? "active" : "";
    button.addEventListener("click", () => {
      state.forms[state.target] = createInitialFormState(state.target, sex);
      renderRiskForm();
      requestPrediction();
    });
    templateButtons.appendChild(button);
  });

  const resetButton = document.createElement("button");
  resetButton.type = "button";
  resetButton.textContent = "Reset current";
  resetButton.addEventListener("click", () => {
    state.forms[state.target] = createInitialFormState(state.target, formState.sex);
    renderRiskForm();
    requestPrediction();
  });
  templateButtons.appendChild(resetButton);

  const sexToggle = document.getElementById("sexToggle");
  ["female", "male"].forEach((sex) => {
    const button = document.createElement("button");
    button.type = "button";
    button.className = formState.sex === sex ? "active" : "";
    button.textContent = sex.charAt(0).toUpperCase() + sex.slice(1);
    button.addEventListener("click", () => {
      currentFormState().sex = sex;
      renderRiskForm();
      requestPrediction();
    });
    sexToggle.appendChild(button);
  });

  const numericContainer = document.getElementById("numericFields");
  numericFields.forEach((field) => {
    const node = document.createElement("div");
    node.className = "field-card";
    const value = formState[field.key];
    node.innerHTML = `
      <label>
        <span>${field.label}</span>
        <output id="output-${field.key}">${Number(value).toFixed(field.digits)}</output>
      </label>
      <input
        type="range"
        min="${field.min}"
        max="${field.max}"
        step="${field.step || 0.01}"
        value="${value}"
        id="field-${field.key}"
      >
    `;
    numericContainer.appendChild(node);

    const input = node.querySelector("input");
    const output = node.querySelector("output");
    input.addEventListener("input", () => {
      const parsed = field.digits === 0 ? Number(input.value) : Number(input.value);
      formState[field.key] = round(parsed, field.digits);
      output.textContent = Number(formState[field.key]).toFixed(field.digits);
      if (field.key === "fi" && state.target === "transition_to_frailty" && formState[field.key] > 0.24) {
        formState[field.key] = 0.24;
        input.value = "0.24";
        output.textContent = "0.24";
      }
      debouncedPrediction();
    });
  });

  const binaryGroups = document.getElementById("binaryGroups");
  target.formGroups.forEach((group) => {
    const wrapper = document.createElement("section");
    wrapper.className = "binary-group";
    wrapper.innerHTML = `<h3>${group.label}</h3>`;
    const grid = document.createElement("div");
    grid.className = "binary-grid";

    group.fields.forEach((field) => {
      const item = document.createElement("label");
      item.className = "toggle-card";
      const checked = Boolean(formState.selected_binary[field.key]);
      item.innerHTML = `
        <span>${field.label}</span>
        <span style="display:inline-flex; align-items:center; gap:0.8rem;">
          <input type="checkbox" ${checked ? "checked" : ""} data-field="${field.key}">
          <span class="toggle-knob"></span>
        </span>
      `;
      const input = item.querySelector("input");
      input.addEventListener("change", () => {
        formState.selected_binary[field.key] = input.checked ? 1 : 0;
        debouncedPrediction();
      });
      grid.appendChild(item);
    });

    wrapper.appendChild(grid);
    binaryGroups.appendChild(wrapper);
  });

  document.getElementById("scoreProfileButton").addEventListener("click", () => requestPrediction());
  document.getElementById("resetTargetButton").addEventListener("click", () => {
    state.forms[state.target] = createInitialFormState(state.target, currentFormState().sex);
    renderRiskForm();
    requestPrediction();
  });
}

function buildPredictionPayload() {
  const formState = currentFormState();
  return {
    sex: formState.sex,
    age: formState.age,
    height_cm: formState.height_cm,
    weight_kg: formState.weight_kg,
    previous_weight_kg: formState.previous_weight_kg,
    fi: formState.fi,
    fi_prev: formState.fi_prev,
    fi_prev_prev: formState.fi_prev_prev,
    selected_binary: formState.selected_binary,
  };
}

function updateRiskPill(label, className) {
  const pill = document.getElementById("riskPill");
  pill.textContent = label;
  pill.className = `risk-pill ${className}`;
}

function renderGauge(probability, threshold) {
  const svg = document.getElementById("gaugeSvg");
  svg.innerHTML = "";
  const center = 120;
  const radius = 84;
  const circumference = 2 * Math.PI * radius;
  const progressLength = circumference * clamp(probability, 0, 1);
  const thresholdAngle = -90 + threshold * 360;
  const theta = (thresholdAngle * Math.PI) / 180;
  const markerX = center + Math.cos(theta) * radius;
  const markerY = center + Math.sin(theta) * radius;

  svg.appendChild(createSvgElement("circle", {
    cx: center,
    cy: center,
    r: radius,
    fill: "none",
    stroke: "rgba(24,50,59,0.08)",
    "stroke-width": 16,
  }));

  const progress = createSvgElement("circle", {
    cx: center,
    cy: center,
    r: radius,
    fill: "none",
    stroke: "url(#gaugeGradient)",
    "stroke-width": 16,
    "stroke-linecap": "round",
    transform: `rotate(-90 ${center} ${center})`,
    "stroke-dasharray": `${circumference} ${circumference}`,
    "stroke-dashoffset": `${circumference}`,
  });

  const defs = createSvgElement("defs");
  const gradient = createSvgElement("linearGradient", {
    id: "gaugeGradient",
    x1: "0%",
    y1: "0%",
    x2: "100%",
    y2: "100%",
  });
  gradient.appendChild(createSvgElement("stop", { offset: "0%", "stop-color": "#184f56" }));
  gradient.appendChild(createSvgElement("stop", { offset: "100%", "stop-color": "#c77b49" }));
  defs.appendChild(gradient);
  svg.appendChild(defs);
  svg.appendChild(progress);

  svg.appendChild(createSvgElement("circle", {
    cx: center,
    cy: center,
    r: 58,
    fill: "rgba(255,252,247,0.88)",
  }));

  svg.appendChild(createSvgElement("line", {
    x1: center,
    y1: center,
    x2: markerX,
    y2: markerY,
    stroke: "#c77b49",
    "stroke-width": 4,
    "stroke-linecap": "round",
    opacity: "0.6",
  }));

  svg.appendChild(createSvgElement("circle", {
    cx: markerX,
    cy: markerY,
    r: 7,
    fill: "#c77b49",
  }));

  requestAnimationFrame(() => {
    progress.style.transition = "stroke-dashoffset 1100ms cubic-bezier(.2,.8,.2,1)";
    progress.setAttribute("stroke-dashoffset", `${circumference - progressLength}`);
  });
}

function renderResultMetrics(payload) {
  const metrics = document.getElementById("resultMetrics");
  metrics.innerHTML = `
    <article class="result-metric">
      <span>Relative To Cohort</span>
      <strong>${payload.relativeToCohort.toFixed(2)}x</strong>
    </article>
    <article class="result-metric">
      <span>Vs Same-Sex Reference</span>
      <strong>${formatSignedPercent(payload.deltaVsReference)}</strong>
    </article>
    <article class="result-metric">
      <span>Computed BMI</span>
      <strong>${payload.bmi.toFixed(1)}</strong>
    </article>
  `;
}

function renderImpactInsights(impacts) {
  const list = document.getElementById("impactList");
  const positive = [...impacts].sort((a, b) => b.impact - a.impact).slice(0, 3);
  list.innerHTML = positive
    .map(
      (item) => `
        <article>
          <strong>${item.label}</strong> is shifting the score by <strong>${formatSignedPercent(item.impact)}</strong>
          relative to the same-sex reference profile.
        </article>
      `
    )
    .join("");
}

function renderPrediction(payload) {
  const statusClass = payload.statusClass.replace("risk-", "");
  updateRiskPill(`${payload.statusLabel} risk zone`, statusClass);
  renderGauge(payload.probability, payload.threshold);
  document.getElementById("probabilityValue").textContent = formatPercent(payload.probability);
  document.getElementById("probabilityMeta").textContent =
    `Threshold ${formatPercent(payload.threshold)}. Test-set event rate ${formatPercent(payload.eventRate)}.`;
  renderResultMetrics(payload);
  renderChart(document.getElementById("impactChart"), {
    type: "horizontal_bar",
    items: payload.impacts.map((item) => ({
      label: item.label,
      value: item.impact,
      color: item.impact >= 0 ? "#184f56" : "#c77b49",
    })),
    diverging: true,
  });
  renderImpactInsights(payload.impacts);
}

function renderPredictionError(message) {
  updateRiskPill("Input issue", "watch");
  document.getElementById("probabilityValue").textContent = "--";
  document.getElementById("probabilityMeta").textContent = message;
  document.getElementById("resultMetrics").innerHTML = "";
  document.getElementById("impactChart").innerHTML = "";
  document.getElementById("impactList").innerHTML = "";
}

async function requestPrediction() {
  if (state.predictionAbort) {
    state.predictionAbort.abort();
  }
  state.predictionAbort = new AbortController();
  updateRiskPill("Scoring", "watch");
  document.getElementById("probabilityMeta").textContent = "Running the saved best model for the current target.";

  try {
    const response = await fetch(`/api/predict/${state.target}`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(buildPredictionPayload()),
      signal: state.predictionAbort.signal,
    });

    const payload = await response.json();
    if (!response.ok) {
      throw new Error(payload.error || "Prediction failed");
    }
    renderPrediction(payload);
  } catch (error) {
    if (error.name === "AbortError") {
      return;
    }
    renderPredictionError(error.message);
  }
}

let predictionTimeout = null;
function debouncedPrediction() {
  window.clearTimeout(predictionTimeout);
  predictionTimeout = window.setTimeout(() => requestPrediction(), 220);
}

function renderChart(container, spec) {
  const frame = container.querySelector(".chart-frame") || container;
  const tooltip = container.querySelector(".chart-tooltip");
  const legend = container.querySelector(".chart-legend");
  frame.innerHTML = "";
  if (tooltip) {
    tooltip.innerHTML = "";
    tooltip.style.transform = "translate(-9999px, -9999px)";
  }
  if (legend) {
    legend.innerHTML = "";
  }

  if (spec.type === "grouped_bar" || (!spec.type && spec.categories && spec.series?.[0]?.values)) {
    renderGroupedBarChart(frame, tooltip, legend, spec);
  } else if (spec.type === "horizontal_bar") {
    renderHorizontalBarChart(frame, tooltip, legend, spec);
  } else {
    renderLineChart(frame, tooltip, legend, spec);
  }
}

function renderGroupedBarChart(frame, tooltip, legend, spec) {
  const width = 920;
  const height = 500;
  const margin = { top: 24, right: 24, bottom: 110, left: 62 };
  const plotWidth = width - margin.left - margin.right;
  const plotHeight = height - margin.top - margin.bottom;
  const chartBottom = margin.top + plotHeight;
  const svg = createSvgElement("svg", { viewBox: `0 0 ${width} ${height}` });

  const yScale = linearScale(spec.yDomain || [0, 1], [chartBottom, margin.top]);
  const seriesCount = spec.series.length;
  const step = plotWidth / spec.categories.length;
  const groupWidth = step * 0.72;
  const barWidth = groupWidth / Math.max(seriesCount, 1);

  for (let tick = 0; tick <= 5; tick += 1) {
    const value = tick / 5;
    const y = yScale(value);
    svg.appendChild(createSvgElement("line", { x1: margin.left, y1: y, x2: width - margin.right, y2: y, class: "grid-line" }));
    const label = createSvgElement("text", { x: margin.left - 10, y: y + 4, "text-anchor": "end", class: "tick-label" });
    label.textContent = value.toFixed(1);
    svg.appendChild(label);
  }

  svg.appendChild(createSvgElement("line", { x1: margin.left, y1: chartBottom, x2: width - margin.right, y2: chartBottom, class: "axis-line" }));

  spec.categories.forEach((category, categoryIndex) => {
    appendWrappedText(svg, {
      text: category,
      x: margin.left + categoryIndex * step + step / 2,
      y: height - 44,
      className: "tick-label",
      anchor: "middle",
      lineHeight: 15,
    });
  });

  const axisLabel = createSvgElement("text", {
    x: width / 2,
    y: height - 10,
    "text-anchor": "middle",
    class: "axis-label",
  });
  axisLabel.textContent = "Metric";
  svg.appendChild(axisLabel);

  spec.series.forEach((series, seriesIndex) => {
    series.values.forEach((value, categoryIndex) => {
      const x = margin.left + categoryIndex * step + (step - groupWidth) / 2 + seriesIndex * barWidth;
      const y = yScale(value);
      const bar = createSvgElement("rect", {
        x,
        y: chartBottom,
        width: Math.max(barWidth - 6, 6),
        height: 0,
        rx: 10,
        fill: series.color,
        opacity: series.model === "mlp_dnn" ? "1" : "0.88",
        style: "transition: y 900ms cubic-bezier(.2,.8,.2,1), height 900ms cubic-bezier(.2,.8,.2,1);",
      });

      bar.addEventListener("mousemove", (event) => {
        if (!tooltip) return;
        tooltip.innerHTML = `<strong>${series.label}</strong><br>${category}: ${value.toFixed(3)}`;
        tooltip.style.transform = `translate(${event.offsetX + 16}px, ${event.offsetY + 16}px)`;
      });
      bar.addEventListener("mouseleave", () => {
        if (!tooltip) return;
        tooltip.style.transform = "translate(-9999px, -9999px)";
      });

      svg.appendChild(bar);
      requestAnimationFrame(() => {
        bar.setAttribute("y", y);
        bar.setAttribute("height", Math.max(chartBottom - y, 0));
      });
    });

    if (legend) {
      const item = document.createElement("div");
      item.className = "legend-item";
      item.innerHTML = `<span class="legend-dot" style="background:${series.color}"></span>${series.label}`;
      legend.appendChild(item);
    }
  });

  frame.appendChild(svg);
}

function renderHorizontalBarChart(frame, tooltip, legend, spec) {
  const items = spec.items;
  const width = 920;
  const rowHeight = 62;
  const height = Math.max(380, items.length * rowHeight + 140);
  const margin = { top: 24, right: 42, bottom: 86, left: 250 };
  const plotWidth = width - margin.left - margin.right;
  const minValue = spec.diverging ? Math.min(0, ...items.map((item) => item.value)) : 0;
  const maxValue = Math.max(...items.map((item) => item.value), 0.001);
  const xScale = linearScale([minValue, maxValue * 1.08], [margin.left, width - margin.right]);
  const zeroX = xScale(0);
  const svg = createSvgElement("svg", { viewBox: `0 0 ${width} ${height}` });

  svg.appendChild(createSvgElement("line", { x1: zeroX, y1: margin.top, x2: zeroX, y2: height - margin.bottom, class: "axis-line" }));

  for (let tick = 0; tick <= 4; tick += 1) {
    const value = minValue + ((maxValue - minValue) * tick) / 4;
    const x = xScale(value);
    svg.appendChild(createSvgElement("line", { x1: x, y1: margin.top, x2: x, y2: height - margin.bottom, class: "grid-line" }));
    const label = createSvgElement("text", { x, y: height - 42, "text-anchor": "middle", class: "tick-label" });
    label.textContent = value.toFixed(spec.diverging ? 2 : 2);
    svg.appendChild(label);
  }

  const axisLabel = createSvgElement("text", {
    x: width / 2,
    y: height - 14,
    "text-anchor": "middle",
    class: "axis-label",
  });
  axisLabel.textContent = spec.diverging ? "Estimated change in predicted risk" : "AUROC drop after ablation";
  svg.appendChild(axisLabel);

  items.forEach((item, index) => {
    const y = margin.top + index * rowHeight + 8;
    const barY = y + 12;
    appendWrappedText(svg, {
      text: item.label,
      x: margin.left - 14,
      y: y + 12,
      className: "tick-label",
      anchor: "end",
      lineHeight: 15,
      lines: splitLabel(item.label, 18),
    });

    const finalX = item.value >= 0 ? zeroX : xScale(item.value);
    const finalWidth = Math.abs(xScale(item.value) - zeroX);
    const bar = createSvgElement("rect", {
      x: zeroX,
      y: barY,
      width: 0,
      height: 22,
      rx: 11,
      fill: item.color,
      opacity: item.value === items[0].value ? "1" : "0.88",
      style: "transition: x 900ms cubic-bezier(.2,.8,.2,1), width 900ms cubic-bezier(.2,.8,.2,1);",
    });
    bar.addEventListener("mousemove", (event) => {
      if (!tooltip) return;
      tooltip.innerHTML = `<strong>${item.label}</strong><br>${item.value >= 0 ? "+" : ""}${item.value.toFixed(3)}`;
      tooltip.style.transform = `translate(${event.offsetX + 16}px, ${event.offsetY + 16}px)`;
    });
    bar.addEventListener("mouseleave", () => {
      if (!tooltip) return;
      tooltip.style.transform = "translate(-9999px, -9999px)";
    });
    svg.appendChild(bar);
    requestAnimationFrame(() => {
      bar.setAttribute("x", finalX);
      bar.setAttribute("width", Math.max(finalWidth, 2));
    });
  });

  frame.appendChild(svg);
  if (legend && spec.diverging) {
    legend.innerHTML = `
      <div class="legend-item"><span class="legend-dot" style="background:#184f56"></span>Raises predicted risk</div>
      <div class="legend-item"><span class="legend-dot" style="background:#c77b49"></span>Lowers predicted risk</div>
    `;
  }
}

function pathFromPoints(points, xScale, yScale) {
  return points
    .map((point, index) => `${index === 0 ? "M" : "L"} ${xScale(point.x).toFixed(2)} ${yScale(point.y).toFixed(2)}`)
    .join(" ");
}

function nearestPoint(points, xValue) {
  let nearest = points[0];
  let nearestDistance = Math.abs(points[0].x - xValue);
  for (let index = 1; index < points.length; index += 1) {
    const distance = Math.abs(points[index].x - xValue);
    if (distance < nearestDistance) {
      nearest = points[index];
      nearestDistance = distance;
    }
  }
  return nearest;
}

function renderLineChart(frame, tooltip, legend, spec) {
  const width = 920;
  const height = 520;
  const margin = { top: 24, right: 30, bottom: 84, left: 68 };
  const svg = createSvgElement("svg", { viewBox: `0 0 ${width} ${height}` });
  const xScale = linearScale(spec.xDomain || [0, 1], [margin.left, width - margin.right]);
  const yScale = linearScale(spec.yDomain || [0, 1], [height - margin.bottom, margin.top]);

  for (let tick = 0; tick <= 5; tick += 1) {
    const xValue = tick / 5;
    const x = xScale(xValue);
    const yValue = tick / 5;
    const y = yScale(yValue);

    svg.appendChild(createSvgElement("line", { x1: x, y1: margin.top, x2: x, y2: height - margin.bottom, class: "grid-line" }));
    svg.appendChild(createSvgElement("line", { x1: margin.left, y1: y, x2: width - margin.right, y2: y, class: "grid-line" }));

    const xLabel = createSvgElement("text", { x, y: height - 44, "text-anchor": "middle", class: "tick-label" });
    xLabel.textContent = xValue.toFixed(1);
    svg.appendChild(xLabel);

    const yLabel = createSvgElement("text", { x: margin.left - 10, y: y + 4, "text-anchor": "end", class: "tick-label" });
    yLabel.textContent = yValue.toFixed(1);
    svg.appendChild(yLabel);
  }

  svg.appendChild(createSvgElement("line", { x1: margin.left, y1: height - margin.bottom, x2: width - margin.right, y2: height - margin.bottom, class: "axis-line" }));
  svg.appendChild(createSvgElement("line", { x1: margin.left, y1: margin.top, x2: margin.left, y2: height - margin.bottom, class: "axis-line" }));

  const xAxis = createSvgElement("text", { x: width / 2, y: height - 12, "text-anchor": "middle", class: "axis-label" });
  xAxis.textContent = spec.xLabel;
  svg.appendChild(xAxis);

  const yAxis = createSvgElement("text", {
    x: 18,
    y: height / 2,
    transform: `rotate(-90 18 ${height / 2})`,
    "text-anchor": "middle",
    class: "axis-label",
  });
  yAxis.textContent = spec.yLabel;
  svg.appendChild(yAxis);

  const pathSeries = [];
  if (spec.baseline) {
    const baselinePath = createSvgElement("path", {
      d: pathFromPoints(spec.baseline.points, xScale, yScale),
      fill: "none",
      stroke: spec.baseline.color,
      "stroke-width": 3,
      "stroke-dasharray": "10 10",
      opacity: "0.7",
    });
    svg.appendChild(baselinePath);
    if (legend) {
      const item = document.createElement("div");
      item.className = "legend-item";
      item.innerHTML = `<span class="legend-dot" style="background:${spec.baseline.color}"></span>${spec.baseline.label}`;
      legend.appendChild(item);
    }
  }

  spec.series.forEach((series) => {
    const path = createSvgElement("path", {
      d: pathFromPoints(series.points, xScale, yScale),
      fill: "none",
      stroke: series.color,
      "stroke-width": series.model === "mlp_dnn" ? 4 : 3,
      "stroke-linecap": "round",
      "stroke-linejoin": "round",
    });
    svg.appendChild(path);
    pathSeries.push({ series, path });
    if (legend) {
      const item = document.createElement("div");
      item.className = "legend-item";
      item.innerHTML = `<span class="legend-dot" style="background:${series.color}"></span>${series.label}`;
      legend.appendChild(item);
    }
  });

  frame.appendChild(svg);

  pathSeries.forEach(({ path }) => {
    const length = path.getTotalLength();
    path.style.strokeDasharray = String(length);
    path.style.strokeDashoffset = String(length);
    path.getBoundingClientRect();
    path.style.transition = "stroke-dashoffset 1200ms cubic-bezier(.2,.8,.2,1)";
    path.style.strokeDashoffset = "0";
  });

  const overlay = createSvgElement("rect", {
    x: margin.left,
    y: margin.top,
    width: width - margin.left - margin.right,
    height: height - margin.top - margin.bottom,
    fill: "transparent",
  });
  const hoverLine = createSvgElement("line", {
    x1: 0,
    y1: margin.top,
    x2: 0,
    y2: height - margin.bottom,
    stroke: "rgba(24,50,59,0.22)",
    "stroke-width": 1.5,
    opacity: "0",
  });
  svg.appendChild(hoverLine);

  const focusDots = spec.series.map((series) => {
    const circle = createSvgElement("circle", {
      cx: 0,
      cy: 0,
      r: 5,
      fill: series.color,
      opacity: "0",
    });
    svg.appendChild(circle);
    return circle;
  });

  overlay.addEventListener("mousemove", (event) => {
    const bounds = svg.getBoundingClientRect();
    const scaleX = width / bounds.width;
    const scaleY = height / bounds.height;
    const pointerX = (event.clientX - bounds.left) * scaleX;
    const pointerY = (event.clientY - bounds.top) * scaleY;
    const xValue = clamp(
      inverseLinearScale([margin.left, width - margin.right], spec.xDomain || [0, 1], pointerX),
      spec.xDomain ? spec.xDomain[0] : 0,
      spec.xDomain ? spec.xDomain[1] : 1
    );

    hoverLine.setAttribute("x1", xScale(xValue));
    hoverLine.setAttribute("x2", xScale(xValue));
    hoverLine.setAttribute("opacity", "1");

    const rows = spec.series.map((series, index) => {
      const point = nearestPoint(series.points, xValue);
      focusDots[index].setAttribute("cx", xScale(point.x));
      focusDots[index].setAttribute("cy", yScale(point.y));
      focusDots[index].setAttribute("opacity", "1");
      return `<div><strong style="color:${series.color}">${series.label}</strong>: ${point.y.toFixed(3)}</div>`;
    });

    if (tooltip) {
      tooltip.innerHTML = `<div><strong>${spec.xLabel}</strong>: ${xValue.toFixed(3)}</div>${rows.join("")}`;
      tooltip.style.transform = `translate(${pointerX / scaleX + 18}px, ${pointerY / scaleY + 18}px)`;
    }
  });

  overlay.addEventListener("mouseleave", () => {
    hoverLine.setAttribute("opacity", "0");
    focusDots.forEach((dot) => dot.setAttribute("opacity", "0"));
    if (tooltip) {
      tooltip.style.transform = "translate(-9999px, -9999px)";
    }
  });

  svg.appendChild(overlay);
}

function renderAll() {
  ensureFormState(state.target);
  renderTargetToggle();
  renderHero();
  renderStoryIntro();
  renderStoryScenes();
  renderRiskForm();
  renderClosing();
  applyFadeObserver();
  requestPrediction();
}

renderAll();
