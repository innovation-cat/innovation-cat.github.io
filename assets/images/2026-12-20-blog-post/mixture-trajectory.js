(function () {
  "use strict";

  const demo = document.getElementById("mixture-trajectory");
  if (!demo) return;

  const budget = demo.querySelector("#mixture-budget");
  const cursor = demo.querySelector("[data-cursor]");
  const format = new Intl.NumberFormat("en-US", { maximumFractionDigits: 2 });

  function show(field, value) {
    demo.querySelector("[data-" + field + "]").textContent = value;
  }

  function render() {
    const total = budget.valueAsNumber;
    const x = total / 30 - 1;
    const mathShare = 2 / 3 - x / 6;
    const gain = x * x;

    budget.setAttribute("aria-valuetext", total + " billion tokens");
    show("total", total + "B");
    show("base-general", format.format(total / 3) + "B");
    show("base-math", format.format(total * 2 / 3) + "B");
    show("best-general", format.format(total * (1 - mathShare)) + "B");
    show("best-math", format.format(total * mathShare) + "B");
    show("share", (100 * mathShare).toFixed(1) + "%");
    show("gain", "+" + gain.toFixed(2) + " pts");

    // Budget 30..90B spans x = 84..504. The two share endpoints are y = 48 and 198.
    cursor.setAttribute("transform", "translate(" + (84 + 210 * x) + " 0)");
    cursor.querySelector("[data-best]").setAttribute("cy", 48 + 75 * x);
  }

  budget.addEventListener("input", render);
  render();
  cursor.setAttribute("visibility", "visible");
  demo.querySelectorAll("[hidden]").forEach(element => { element.hidden = false; });
}());
