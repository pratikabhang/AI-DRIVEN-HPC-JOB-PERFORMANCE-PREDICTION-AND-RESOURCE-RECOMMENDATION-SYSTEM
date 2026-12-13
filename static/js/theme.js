// Applies the saved theme before first paint (no flash). Loaded synchronously from <head>.
(function () {
  try {
    var t = localStorage.getItem("hpcadv-theme");
    if (t === "dark" || t === "light") document.documentElement.setAttribute("data-theme", t);
  } catch (e) { /* storage disabled: follow the system theme */ }
})();
