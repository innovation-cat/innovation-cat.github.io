(function () {
  "use strict";

  const demo = document.getElementById("static-dynamic-distribution");
  if (!demo) return;

  const categories = [
    { label: "General data", color: "#52657e", start: 55, end: 25 },
    { label: "Domain-specific data", color: "#3a69ac", start: 20, end: 30 },
    { label: "Reasoning data", color: "#1b766c", start: 15, end: 25 },
    { label: "Advanced task data", color: "#7955a3", start: 10, end: 20 }
  ];
  const slider = demo.querySelector("input");
  const progress = demo.querySelector("output");
  const legend = demo.querySelector("ul");
  const format = new Intl.NumberFormat("en-US", { maximumFractionDigits: 1 });

  function buildBar(element, label) {
    const segments = categories.map(({ color }) => {
      const segment = document.createElement("span");
      segment.style.setProperty("--distribution-color", color);
      segment.setAttribute("aria-hidden", "true");
      element.append(segment);
      return segment;
    });
    return function update(shares) {
      const summary = shares.map((share, index) => {
        const value = format.format(share) + "%";
        const name = categories[index].label + " " + value;
        segments[index].style.setProperty("--distribution-share", share + "%");
        segments[index].textContent = value;
        segments[index].title = name;
        return name;
      });
      element.setAttribute("aria-label", label + ": " + summary.join(", "));
    };
  }

  categories.forEach(({ label, color }) => {
    const item = document.createElement("li");
    item.style.setProperty("--distribution-color", color);
    item.textContent = label;
    legend.append(item);
  });
  const staticBar = buildBar(demo.querySelector("[data-static]"), "Static mixture");
  const dynamicBar = buildBar(demo.querySelector("[data-dynamic]"), "Dynamic mixture");
  staticBar(categories.map(({ start }) => start));

  function render() {
    const position = slider.valueAsNumber;
    progress.value = position + "%";
    dynamicBar(categories.map(({ start, end }) => (start * (100 - position) + end * position) / 100));
  }

  slider.addEventListener("input", render);
  render();
  demo.querySelector(".distribution-compare__interactive").hidden = false;
}());
