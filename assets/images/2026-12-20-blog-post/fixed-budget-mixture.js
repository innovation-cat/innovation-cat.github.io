(function () {
  "use strict";

  const demo = document.getElementById("fixed-budget-mixture");
  if (!demo) return;

  const slider = demo.querySelector("#math-budget");
  const marker = demo.querySelector("[data-marker]");
  const presets = demo.querySelectorAll("[data-tokens]");
  const budget = Number(slider.max);

  function render() {
    const math = slider.valueAsNumber;
    const general = budget - math;
    const share = 100 * math / budget;
    // Completing the square gives the gap from the predicted peak of 80.
    const gap = 0.04 * (math - 20) ** 2;
    const score = 80 - gap;
    const counts = math + "B math tokens (" + Math.round(share) + "%), " + general + "B general tokens";
    slider.setAttribute("aria-valuetext", counts);
    demo.querySelector("[data-general]").textContent = general + "B";
    demo.querySelector("[data-math]").textContent = math + "B";
    demo.querySelector("[data-share]").textContent = Math.round(share) + "%";
    demo.querySelector("[data-score]").textContent = score.toFixed(2);
    demo.querySelector("[data-gap]").textContent = gap.toFixed(2);
    demo.style.setProperty("--math-share", share + "%");
    presets.forEach(button => {
      button.setAttribute("aria-pressed", Number(button.dataset.tokens) === math);
    });

    // The plot spans x = 48..498 for 0..30B and y = 216..56 for scores 64..80.
    const x = 48 + 15 * math;
    const y = 56 + 10 * gap;
    marker.setAttribute("transform", "translate(" + x + " " + y + ")");
    marker.querySelector("line").setAttribute("y2", Math.max(12, 216 - y));
    marker.setAttribute("visibility", "visible");
  }

  slider.addEventListener("input", render);
  presets.forEach(button => button.addEventListener("click", () => {
    slider.value = button.dataset.tokens;
    render();
  }));
  render();
  demo.querySelector("[data-instructions]").hidden = false;
  demo.querySelector(".fixed-mixture__controls").hidden = false;
}());
