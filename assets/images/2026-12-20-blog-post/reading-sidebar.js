(function () {
  "use strict";

  const overview = document.getElementById("scaling-contents");
  const main = overview?.closest("#main");
  const nav = overview?.querySelector("nav")?.cloneNode(true);
  const author = main?.querySelector(":scope > .sidebar");
  if (!main || !nav || !author || typeof HTMLElement.prototype.showPopover !== "function") return;

  // Limit the sidebar copy to three levels so deeper headings keep their parent active.
  nav.querySelectorAll("ul ul ul ul").forEach((list) => list.remove());

  const entries = Array.from(nav.querySelectorAll("a[href^='#']"), (link) => ({
    link,
    heading: document.getElementById(link.hash.slice(1))
  })).filter(({ heading }) => heading);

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
      let next = entries[0]?.link;
      for (const entry of entries) {
        if (entry.heading.getBoundingClientRect().top > readingLine) break;
        next = entry.link;
      }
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
  if (masthead && window.ResizeObserver) new ResizeObserver(scheduleUpdate).observe(masthead);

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
    entry.heading.scrollIntoView({ block: "start", behavior: reducedMotion.matches ? "instant" : "smooth" });
    scheduleUpdate();
  }, true);

  setOpen(desktop.matches);
}());
