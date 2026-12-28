// Copyright 2026 50Hertz Transmission GmbH and Elia Transmission Belgium SA/NV
//
// This Source Code Form is subject to the terms of the Mozilla Public License, v. 2.0.
// If a copy of the MPL was not distributed with this file,
// you can obtain one at https://mozilla.org/MPL/2.0/.
// Mozilla Public License, version 2.0

// Adds sliders to mismatch.html that hide the strategies above a limit. Plotly runs this after drawing the figure
// and replaces {plot_id}. Every point holds its values for the filters of layout.meta in customdata.
const plot = document.getElementById("{plot_id}");
const filters = plot.layout.meta.filters;
const allY = plot.data.map((trace) => trace.y);

const panel = document.createElement("div");
panel.style.cssText =
  "position:sticky;top:0;z-index:10;display:flex;flex-wrap:wrap;gap:12px 28px;align-items:end;padding:12px 80px;" +
  "background:#ffffff;border-bottom:1px solid #e7e7e7;font:14px 'Open Sans',verdana,arial,sans-serif;color:#191919";
const sliders = filters.map(({ label, max }) => {
  const control = document.createElement("label");
  const caption = document.createElement("div");
  const slider = document.createElement("input");
  Object.assign(slider, { type: "range", min: 0, max, step: 1, value: max });
  slider.style.width = "150px";
  slider.addEventListener("input", update);
  control.append(caption, slider);
  panel.append(control);
  return { label, max, slider, caption };
});
const reset = document.createElement("button");
reset.textContent = "Show all";
reset.addEventListener("click", () => {
  sliders.forEach(({ slider, max }) => (slider.value = max));
  update();
});
panel.append(reset);
plot.parentElement.prepend(panel);

// A value is missing if the AC validation failed. Such a strategy only passes a filter that is not in use.
function isShown(values) {
  return sliders.every(({ slider, max }, index) => {
    const limit = Number(slider.value);
    return limit >= max || (values[index] !== null && values[index] <= limit);
  });
}

function describe(trace, shown) {
  const total = shown.length;
  const indices = shown.flatMap((visible, index) => (visible ? [index] : []));
  const dcBetter = indices.filter((index) => trace.x[index] > 0);
  const confirmed = dcBetter.filter((index) => trace.allY[index] > 0).length;
  const failed = indices.filter((index) => trace.allY[index] === null).length;
  const share = dcBetter.length ? ` (${Math.round((100 * confirmed) / dcBetter.length)}%)` : "";
  return (
    `<br><span style="font-size:12px">${indices.length} of ${total} strategies` +
    ` · ${confirmed} of ${dcBetter.length} better in DC also better in AC${share}` +
    (failed ? ` · ${failed} failed in AC, not plotted` : "") +
    "</span>"
  );
}

const gridNames = plot.data.map((_, index) => plot.layout.annotations[index].text);

function update() {
  sliders.forEach(({ label, slider, caption }) => (caption.textContent = `${label} ≤ ${slider.value}`));
  const titles = {};
  const y = plot.data.map((trace, index) => {
    const shown = trace.customdata.map(isShown);
    titles[`annotations[${index}].text`] =
      gridNames[index] + describe({ x: trace.x, allY: allY[index] }, shown);
    return allY[index].map((value, point) => (shown[point] ? value : null));
  });
  Plotly.update(plot, { y }, titles);
}

// Keep the axes in place while filtering, so that the remaining strategies do not move. Only the axes of a trace, as an
// odd number of grids leaves a panel without one, which Plotly cannot change.
const axes = plot.data.flatMap(({ xaxis = "x", yaxis = "y" }) => [xaxis, yaxis]);
const fixed = axes.map((axis) => [`${axis[0]}axis${axis.slice(1)}.autorange`, false]);
Plotly.relayout(plot, Object.fromEntries(fixed)).then(update);
