(function () {
  "use strict";

  const main = document.getElementById("main");
  const content = main?.querySelector(":scope > .page .page__content");
  const author = main?.querySelector(":scope > .sidebar");
  if (!content || !author || main.hasAttribute("data-reading-sidebar") ||
      typeof HTMLElement.prototype.showPopover !== "function") return;

  const depth = Number(document.currentScript.dataset.depth);
  const maxDepth = Number.isInteger(depth) && depth > 0 ? depth : 3;
  const nav = document.createElement("nav");
  const entries = [];

  // Tags select headings only. Authors can use the same tag at every depth.
  const headings = Array.from(content.querySelectorAll("h1, h2, h3, h4, h5, h6"))
    .filter(heading => !heading.closest("[data-toc-ignore], [hidden], nav, aside, pre, code"))
    .map(heading => ({ heading, title: heading.textContent.replace(/\s+/g, " ").trim() }))
    .filter(item => item.title);
  const isPart = title => /^part\s+(?:[ivxlcdm]+|\d+)\b/i.test(title);
  const hasParts = headings.some(({ title }) => isPart(title));

  function levelFor(heading, title) {
    const override = Number(heading.dataset.tocLevel);
    if (Number.isInteger(override) && override > 0) return override;
    if (isPart(title)) return 1;
    // Some older posts have stale section IDs. Prefer the visible number.
    const number = title.match(/^(\d+(?:\.\d+)*)(?=[.)\s:—–-]|$)/) ||
      heading.id.match(/^section(\d+(?:\.\d+)*)$/i);
    if (number) return number[1].split(".").length + (hasParts ? 1 : 0);
    if (/^sectionPart(?:[ivxlcdm]+|\d+)$/i.test(heading.id) ||
        /^(?:references?|appendix|appendices|bibliography)\b/i.test(title)) return 1;
    return 0;
  }

  // Keep the first target of every existing fragment, including dotted IDs.
  // Use the previous floating TOC's positional convention for missing/duplicate IDs.
  function ensureAnchor(heading, index) {
    if (heading.id && document.getElementById(heading.id) === heading) return;
    let id = "article-section-" + (index + 1);
    while (document.getElementById(id)) id += "-nav";
    heading.id = id;
  }

  // Attach each entry to its nearest shallower predecessor, even across gaps.
  const parents = [{ level: 0, container: nav }];
  headings.forEach(({ heading, title }, index) => {
    const level = levelFor(heading, title);
    if (!level) return;
    ensureAnchor(heading, index);
    if (level > maxDepth) return;
    while (parents[parents.length - 1].level >= level) parents.pop();
    const parent = parents[parents.length - 1];
    if (!parent.list) {
      parent.list = document.createElement("ul");
      parent.container.append(parent.list);
    }
    const item = document.createElement("li");
    const link = document.createElement("a");
    link.href = "#" + encodeURIComponent(heading.id);
    link.textContent = heading.dataset.tocTitle?.trim() || title;
    item.append(link);
    parent.list.append(item);
    parents.push({ level, container: item });
    entries.push({ link, heading });
  });
  if (!entries.length) return;

  const rail = document.createElement("aside");
  rail.className = "reading-sidebar";
  rail.setAttribute("aria-label", "Reading sidebar");
  rail.innerHTML = [
    '<div class="reading-sidebar__bar">',
    '<span class="reading-sidebar__title">Contents</span>',
    '<button type="button" class="reading-sidebar__toggle" aria-controls="reading-sidebar-panel">',
    '<span class="reading-sidebar__icon" aria-hidden="true"></span></button>',
    '</div>',
    '<div class="reading-sidebar__panel" id="reading-sidebar-panel">',
    '<div class="reading-sidebar__author"><button type="button" class="reading-sidebar__profile-trigger" popovertarget="reading-author-card"><span>About the author</span></button></div>',
    '</div>',
    '<section id="reading-author-card" class="reading-sidebar__author-card" popover="auto" aria-labelledby="reading-author-name">',
    '<div class="reading-sidebar__author-heading"><strong id="reading-author-name">About the author</strong></div>',
    '</section>'
  ].join("");

  const toggle = rail.querySelector("button");
  const panel = rail.querySelector(".reading-sidebar__panel");
  const profile = rail.querySelector(".reading-sidebar__author-card");
  const profileTrigger = rail.querySelector(".reading-sidebar__profile-trigger");
  const profileLabel = profileTrigger.querySelector("span");
  const profileHeading = profile.querySelector("strong");
  const authorName = author.querySelector(".author__name");
  const avatar = author.querySelector(".author__avatar img");
  if (authorName) profileLabel.textContent = profileHeading.textContent = authorName.textContent.trim();
  let profileAnchor = profileTrigger;
  profileTrigger.addEventListener("click", () => { profileAnchor = profileTrigger; });
  if (avatar) {
    const thumbnail = avatar.cloneNode();
    thumbnail.className = "reading-sidebar__avatar";
    thumbnail.alt = "";
    profileLabel.before(thumbnail);
    profileHeading.before(thumbnail.cloneNode());
    const authorButton = document.createElement("button");
    authorButton.type = "button";
    authorButton.className = "reading-sidebar__profile-button";
    authorButton.title = "About the author";
    authorButton.setAttribute("aria-label", "About the author");
    authorButton.setAttribute("popovertarget", profile.id);
    authorButton.append(thumbnail.cloneNode());
    authorButton.addEventListener("click", () => { profileAnchor = authorButton; });
    rail.append(authorButton);
  }

  nav.className = "reading-sidebar__nav";
  nav.setAttribute("aria-label", "On this page");
  panel.prepend(nav);
  author.classList.remove("sticky");
  profile.append(author);
  main.prepend(rail);

  const desktop = window.matchMedia("(min-width: 1000px)");
  const reducedMotion = window.matchMedia("(prefers-reduced-motion: reduce)");
  const masthead = document.querySelector(".masthead");
  let desktopOpen = true;
  let active;
  let frame = 0;
  let headerInset = -1;

  function placeProfile() {
    const anchor = profileAnchor.getBoundingClientRect();
    const margin = 10;
    const gap = 8;
    const viewportWidth = document.documentElement.clientWidth;
    const viewportHeight = document.documentElement.clientHeight;
    const beside = panel.hidden;
    const width = Math.min(320, viewportWidth - 2 * margin, beside ? 320 : anchor.width);
    const leftEdge = beside ? rail.getBoundingClientRect().right + gap : anchor.left;
    const left = Math.max(margin, Math.min(leftEdge, viewportWidth - width - margin));
    const below = !beside && anchor.top < viewportHeight - anchor.bottom;
    const edge = below ? anchor.bottom + gap : viewportHeight - (beside ? anchor.bottom : anchor.top - gap);
    profile.style.width = width + "px";
    profile.style.left = left + "px";
    profile.style.top = below ? edge + "px" : "auto";
    profile.style.bottom = below ? "auto" : Math.max(margin, edge) + "px";
    profile.style.maxHeight = Math.max(0, viewportHeight - Math.max(margin, edge) - margin) + "px";
  }

  profile.addEventListener("beforetoggle", (event) => {
    if (event.newState === "open") placeProfile();
  });

  function scheduleUpdate() {
    if (frame) return;
    frame = window.requestAnimationFrame(function () {
      frame = 0;
      const inset = desktop.matches && masthead ? Math.max(0, Math.ceil(masthead.getBoundingClientRect().bottom)) : 0;
      if (inset !== headerInset) {
        headerInset = inset;
        rail.style.setProperty("--reading-header-inset", inset + "px");
      }
      if (profile.matches(":popover-open")) placeProfile();
      if (panel.hidden) return;
      const readingLine = desktop.matches ? 72 : 108;
      // The visible headings are in document order. Skip hidden levels and
      // keep their nearest visible ancestor active throughout the section.
      let low = 0;
      let high = entries.length;
      while (low + 1 < high) {
        const mid = Math.floor((low + high) / 2);
        if (entries[mid].heading.getBoundingClientRect().top <= readingLine) low = mid;
        else high = mid;
      }
      const next = entries[low].link;
      if (active !== next) {
        active?.removeAttribute("aria-current");
        next?.setAttribute("aria-current", "location");
        active = next;
      }
      if (!active || nav.matches(":hover, :focus-within")) return;
      const item = active.getBoundingClientRect();
      const area = nav.getBoundingClientRect();
      if (item.top < area.top || item.bottom > area.bottom) {
        nav.scrollTop += item.top - area.top - nav.clientHeight / 4;
      }
    });
  }

  function setOpen(open) {
    if (profile.matches(":popover-open")) profile.hidePopover();
    if (desktop.matches) desktopOpen = open;
    if (!open && panel.contains(document.activeElement)) toggle.focus({ preventScroll: true });
    panel.hidden = !open;
    main.dataset.readingSidebar = open ? "open" : "closed";
    toggle.setAttribute("aria-expanded", String(open));
    const label = open ? "Collapse contents sidebar" : "Expand contents sidebar";
    toggle.setAttribute("aria-label", label);
    toggle.title = label;
    scheduleUpdate();
  }

  toggle.addEventListener("click", () => setOpen(panel.hidden));
  rail.addEventListener("keydown", (event) => {
    if (event.key === "Escape" && !panel.hidden && !profile.matches(":popover-open")) {
      event.preventDefault();
      setOpen(false);
    }
  });
  desktop.addEventListener("change", () => setOpen(desktop.matches && desktopOpen));
  window.addEventListener("scroll", scheduleUpdate, { passive: true });
  window.addEventListener("resize", scheduleUpdate);
  if (window.ResizeObserver) {
    const observer = new ResizeObserver(scheduleUpdate);
    observer.observe(content);
    if (masthead) observer.observe(masthead);
  }

  // Lazy embeds can resize above the target during a long smooth scroll.
  // Realign only if we reached the original destination without interruption.
  let jump;
  window.addEventListener("scrollend", () => {
    const pending = jump;
    jump = null;
    if (!pending || location.hash !== pending.link.hash ||
        Math.abs(window.scrollY - pending.destination) > 1) return;
    if (Math.abs(pending.heading.getBoundingClientRect().top - pending.margin) > 1) {
      pending.heading.scrollIntoView({ block: "start", behavior: "instant" });
    }
  });

  nav.addEventListener("click", function (event) {
    if (event.button !== 0 || event.metaKey || event.ctrlKey || event.shiftKey || event.altKey) return;
    const link = event.target.closest("a");
    const entry = entries.find((item) => item.link === link);
    if (!entry) return;
    event.preventDefault();
    event.stopPropagation();
    if (!desktop.matches) setOpen(false);
    if (location.hash !== link.hash) history.pushState(null, "", link.hash);
    entry.heading.tabIndex = -1;
    entry.heading.focus({ preventScroll: true });
    const smooth = !reducedMotion.matches && "onscrollend" in window;
    const margin = parseFloat(getComputedStyle(entry.heading).scrollMarginTop);
    const destination = entry.heading.getBoundingClientRect().top + window.scrollY - margin;
    jump = smooth ? { ...entry, destination, margin } : null;
    entry.heading.scrollIntoView({ block: "start", behavior: smooth ? "smooth" : "instant" });
    scheduleUpdate();
  }, true);

  setOpen(desktop.matches);
}());
