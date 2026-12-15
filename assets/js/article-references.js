(() => {
  const article = document.querySelector(".article-references")?.closest(".page__content");
  if (!article) return;

  const preview = document.createElement("a");
  preview.className = "cite-preview";
  preview.target = "_blank";
  preview.rel = "noopener noreferrer";
  const title = document.createElement("strong");
  const byline = document.createElement("span");
  const source = document.createElement("span");
  source.className = "cite-preview__link";
  preview.append(title, byline, source);

  let active, closeTimer, highlight, highlightTimer;
  function closePreview() {
    if (!active) return;
    clearTimeout(closeTimer);
    preview.remove();
    active = null;
  }

  function leavePreview() {
    // Allow the pointer to cross the small gap between the number and card.
    clearTimeout(closeTimer);
    closeTimer = setTimeout(closePreview, 200);
  }

  function showPreview(cite) {
    clearTimeout(closeTimer);
    if (active === cite) return;
    const entry = document.getElementById(cite.hash.slice(1));
    const paper = entry?.querySelector(".ref-title");
    if (!paper) return;

    active = cite;
    preview.href = paper.href;
    title.textContent = cite.textContent + " " + paper.textContent;
    byline.textContent = entry.querySelector(".ref-authors").textContent;
    const arxiv = paper.pathname.match(/^\/(abs|html)\/(.+)$/);
    source.textContent = (arxiv ? "arXiv " + arxiv[2] : paper.hostname.replace(/^www\./, "")) + " ↗";
    cite.after(preview);

    const rect = cite.getBoundingClientRect();
    const { clientWidth, clientHeight } = document.documentElement;
    const left = rect.left + (rect.width - preview.offsetWidth) / 2;
    const above = rect.top - preview.offsetHeight - 8;
    const top = above >= 12 ? above : rect.bottom + 8;
    preview.style.left = Math.max(12, Math.min(left, clientWidth - preview.offsetWidth - 12)) + "px";
    preview.style.top = Math.max(12, Math.min(top, clientHeight - preview.offsetHeight - 12)) + "px";
  }

  article.querySelectorAll(".article-cite").forEach(cite => {
    cite.addEventListener("pointerenter", e => {
      if (e.pointerType !== "touch") showPreview(cite);
    });
    cite.addEventListener("pointerleave", leavePreview);
    cite.addEventListener("focus", () => {
      if (active === cite) {
        clearTimeout(closeTimer);
        return;
      }
      if (!cite.matches(":focus-visible")) return;
      // Tab can scroll the next citation into view before the next paint.
      requestAnimationFrame(() => {
        if (document.activeElement === cite && !cite.classList.contains("ref-highlight")) {
          showPreview(cite);
        }
      });
    });
    cite.addEventListener("blur", leavePreview);
  });
  preview.addEventListener("pointerenter", () => clearTimeout(closeTimer));
  preview.addEventListener("pointerleave", leavePreview);
  preview.addEventListener("focus", () => clearTimeout(closeTimer));
  preview.addEventListener("blur", leavePreview);
  document.addEventListener("keydown", event => {
    if (event.key !== "Escape" || !active) return;
    if (document.activeElement === preview) active.focus({ preventScroll: true });
    closePreview();
  });
  window.addEventListener("scroll", event => {
    if (active && event.target.contains(active)) closePreview();
  }, { capture: true, passive: true });
  window.addEventListener("resize", closePreview);

  // Handle only bibliography links, before the theme's general smooth-scroll handler.
  article.addEventListener("click", event => {
    const link = event.target.closest(".article-cite, .ref-back");
    if (!link || event.button !== 0 || event.ctrlKey || event.metaKey || event.shiftKey || event.altKey) return;
    const target = document.getElementById(link.hash.slice(1));
    if (!target) return;
    event.preventDefault();
    event.stopPropagation();
    if (location.hash !== link.hash) history.pushState(null, "", link.hash);
    if (link.classList.contains("article-cite")) {
      article.querySelector(".ref-back[aria-current]")?.removeAttribute("aria-current");
      target.querySelector(`.ref-back[href="#${link.id}"]`)?.setAttribute("aria-current", "location");
    }
    target.focus({ preventScroll: true });
    closePreview();
    const reduced = window.matchMedia("(prefers-reduced-motion: reduce)").matches;
    target.scrollIntoView({ block: "center", behavior: reduced ? "instant" : "smooth" });
    clearTimeout(highlightTimer);
    highlight?.classList.remove("ref-highlight");
    highlight = target;
    target.classList.add("ref-highlight");
    highlightTimer = setTimeout(() => target.classList.remove("ref-highlight"), 3000);
  }, true);
})();
