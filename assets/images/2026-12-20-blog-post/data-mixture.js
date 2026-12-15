(function () {
  "use strict";

  const demo = document.getElementById("mid-training-mixture");
  if (!demo) return;

  const domains = [
    { label: "General text", color: "#5f7fd1", start: 70, end: 20 },
    { label: "Math", color: "#be791a", dash: "7 5", start: 8, end: 25 },
    { label: "Code", color: "#168680", start: 10, end: 25 },
    { label: "Science", color: "#8c69c9", start: 10, end: 10 },
    { label: "Reasoning", color: "#cc597b", start: 2, end: 20 }
  ];
  const slider = demo.querySelector("input");
  const progress = demo.querySelector("output");
  const list = demo.querySelector(".data-mixture__shares");
  const format = new Intl.NumberFormat("en-US", { maximumFractionDigits: 2 });
  const left = 66;
  const right = 660;
  const top = 20;
  const bottom = 248;
  const axisMaximum = Math.max(80, Math.ceil(Math.max(...domains.flatMap(({ start, end }) => [start, end])) / 20) * 20);
  const y = (share) => bottom - (bottom - top) * share / axisMaximum;

  function svgElement(tag, attributes, label) {
    const element = document.createElementNS("http://www.w3.org/2000/svg", tag);
    Object.entries(attributes).forEach(([name, value]) => element.setAttribute(name, value));
    if (label) element.textContent = label;
    return element;
  }

  const chart = svgElement("svg", {
    viewBox: "0 0 680 285", width: "680", height: "285", role: "img",
    "aria-label": "Illustrative data shares from pre-training through late mid-training"
  });
  for (let percent = 0; percent <= axisMaximum; percent += 20) {
    const height = y(percent);
    chart.append(
      svgElement("line", { class: "data-mixture__gridline", stroke: "#b8c3bc", x1: left, x2: right, y1: height, y2: height }),
      svgElement("text", { x: left - 12, y: height, "text-anchor": "end", "dominant-baseline": "middle", fill: "currentColor" }, percent + "%")
    );
  }
  const cursor = svgElement("line", {
    class: "data-mixture__cursor", stroke: "#717d76", "stroke-dasharray": "5 5", y1: top, y2: bottom
  });
  chart.append(cursor,
    svgElement("text", { x: left, y: bottom + 26, fill: "currentColor" }, "Pre-training"),
    svgElement("text", { x: right, y: bottom + 26, "text-anchor": "end", fill: "currentColor" }, "Late mid-training")
  );

  domains.forEach(({ color, dash, start, end }) => {
    const line = svgElement("line", {
      class: "data-mixture__line", stroke: color, "stroke-width": 3.5, "stroke-linecap": "round",
      x1: left, x2: right, y1: y(start), y2: y(end)
    });
    if (dash) line.setAttribute("stroke-dasharray", dash);
    chart.append(line);
  });

  const series = domains.map((domain) => {
    const dot = svgElement("circle", {
      class: domain.dash ? "data-mixture__ring" : "data-mixture__dot",
      r: domain.dash ? 8 : 5, fill: domain.dash ? "none" : domain.color,
      stroke: domain.dash ? domain.color : "white", "stroke-width": 2
    });
    chart.append(dot);
    const row = document.createElement("li");
    row.style.setProperty("--series", domain.color);
    row.innerHTML = '<span></span><span class="data-mixture__track" aria-hidden="true"><span></span></span><span class="data-mixture__value"></span>';
    row.firstElementChild.textContent = domain.label;
    list.append(row);
    return { ...domain, dot, row, value: row.lastElementChild };
  });
  // Keep the hollow marker visible when math and code converge.
  chart.append(chart.querySelector(".data-mixture__ring"));

  function render() {
    const percent = Number(slider.value);
    const x = left + (right - left) * percent / 100;
    cursor.setAttribute("x1", x);
    cursor.setAttribute("x2", x);
    progress.value = percent + "%";
    series.forEach(({ start, end, dot, row, value }) => {
      const share = (start * (100 - percent) + end * percent) / 100;
      dot.setAttribute("cx", x);
      dot.setAttribute("cy", y(share));
      row.style.setProperty("--share", share + "%");
      value.textContent = format.format(share) + "%";
    });
  }

  demo.querySelector(".data-mixture__plot").append(chart);
  slider.addEventListener("input", render);
  render();
  demo.querySelector(".data-mixture__interactive").hidden = false;
}());
