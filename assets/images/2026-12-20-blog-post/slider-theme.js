// CSS variables do not cross the iframe boundary. Use native defaults when standalone.
(() => {
  const page = window.frameElement?.ownerDocument;
  if (!page) return;

  const host = page.documentElement;
  function syncSliderTheme() {
    const theme = page.defaultView.getComputedStyle(host);
    for (const name of [
      '--theme-accent', '--theme-scheme', '--theme-surface', '--theme-soft',
      '--theme-ink', '--theme-body', '--theme-muted', '--theme-line'
    ]) {
      document.documentElement.style.setProperty(name, theme.getPropertyValue(name));
    }
  }

  syncSliderTheme();
  new MutationObserver(syncSliderTheme).observe(host, {
    attributes: true,
    attributeFilter: ['data-theme']
  });
})();
