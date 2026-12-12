// Small progressive enhancements: video drop zone, client-side checks, «Аналізую відео…» state,
// full-size figure viewer and the active table-of-contents chip on «Експерименти».
(function () {
  "use strict";

  var MAX_BYTES = 200 * 1024 * 1024;
  var EXT = ["mp4", "avi", "mov", "webm", "mkv"];

  function $(sel, root) { return (root || document).querySelector(sel); }
  function $all(sel, root) { return Array.prototype.slice.call((root || document).querySelectorAll(sel)); }

  function setBusy(form) {
    document.body.classList.add("is-loading");
    $all("button[type=submit]").forEach(function (b) { b.disabled = true; });
    var btn = $("button[type=submit]", form);
    if (btn) {
      btn.disabled = false;
      btn.setAttribute("aria-busy", "true");
      var label = $(".btn-label", btn);
      if (label) { label.dataset.orig = label.textContent; label.textContent = "Аналізую відео…"; }
    }
    var note = $("#busy-note");
    if (note) note.hidden = false;
  }

  // Restore the page when it comes back from the back/forward cache.
  window.addEventListener("pageshow", function (e) {
    if (!e.persisted) return;
    document.body.classList.remove("is-loading");
    $all("button[type=submit]").forEach(function (b) {
      b.disabled = false;
      b.removeAttribute("aria-busy");
      var label = $(".btn-label", b);
      if (label && label.dataset.orig) label.textContent = label.dataset.orig;
    });
    var note = $("#busy-note");
    if (note) note.hidden = true;
  });

  var form = $("#analyze-form");
  var input = $("#video-input");
  var drop = $("#dropzone");
  var error = $("#form-error");

  function showError(msg) {
    if (!error) return;
    error.textContent = msg;
    error.hidden = !msg;
  }

  function check(file) {
    if (!file) return "Виберіть відеофайл або один із прикладів.";
    var ext = (file.name.split(".").pop() || "").toLowerCase();
    if (EXT.indexOf(ext) < 0) return "Непідтримуваний формат. Завантажте відео MP4, AVI, MOV, WebM або MKV.";
    if (file.size > MAX_BYTES) return "Файл завеликий: максимум 200 МБ.";
    if (file.size === 0) return "Файл порожній. Виберіть інше відео.";
    return "";
  }

  function showFile(file) {
    var problem = check(file);
    showError(problem);
    var box = $("#drop-file");
    if (!box) return;
    box.hidden = !file;
    $(".drop-empty", drop).hidden = !!file;
    drop.classList.toggle("has-file", !!file && !problem);
    if (file) {
      $("#file-name").textContent = file.name;
      $("#file-size").textContent = (file.size / 1e6).toFixed(1).replace(".", ",") + " МБ · натисніть, щоб вибрати інший";
    }
  }

  if (form && input && drop) {
    drop.addEventListener("click", function () { input.click(); });
    drop.addEventListener("keydown", function (e) {
      if (e.key === "Enter" || e.key === " ") { e.preventDefault(); input.click(); }
    });
    input.addEventListener("change", function () { showFile(input.files[0]); });
    ["dragenter", "dragover"].forEach(function (ev) {
      drop.addEventListener(ev, function (e) { e.preventDefault(); drop.classList.add("is-over"); });
    });
    ["dragleave", "drop"].forEach(function (ev) {
      drop.addEventListener(ev, function (e) { e.preventDefault(); drop.classList.remove("is-over"); });
    });
    drop.addEventListener("drop", function (e) {
      var files = e.dataTransfer && e.dataTransfer.files;
      if (!files || !files.length) return;
      try { input.files = files; } catch (err) { /* old browsers: keep the picker */ }
      showFile(files[0]);
    });
    form.addEventListener("submit", function (e) {
      var problem = check(input.files[0]);
      if (problem) { e.preventDefault(); showError(problem); return; }
      setBusy(form);
    });
  }

  $all("form.js-analyze").forEach(function (f) {
    if (f === form) return;
    f.addEventListener("submit", function () { setBusy(f); });
  });

  // Figures open full size in a <dialog>; without it (or without JS) the link opens the PNG itself.
  var box = $("#lightbox");
  if (box && typeof box.showModal === "function") {
    var img = $("#lightbox-img"), cap = $("#lightbox-cap"), fileLink = $("#lightbox-open"), fit = $("#lightbox-fit");
    var setActual = function (on) {
      box.classList.toggle("is-actual", on);
      fit.textContent = on ? "Вмістити у вікно" : "Справжній розмір";
    };
    $all("a.zoom").forEach(function (a) {
      a.addEventListener("click", function (e) {
        if (e.metaKey || e.ctrlKey || e.shiftKey || e.button !== 0) return;
        e.preventDefault();
        var text = a.getAttribute("data-caption") || "";
        img.src = a.href;
        img.alt = text;
        cap.textContent = text;
        fileLink.href = a.href;
        setActual(false);
        box.showModal();
      });
    });
    fit.addEventListener("click", function () { setActual(!box.classList.contains("is-actual")); });
    img.addEventListener("click", function () { setActual(!box.classList.contains("is-actual")); });
    $("#lightbox-close").addEventListener("click", function () { box.close(); });
    box.addEventListener("click", function (e) { if (e.target === box) box.close(); });  // backdrop
    box.addEventListener("close", function () { img.src = "data:,"; });
  }

  // Table of contents: mark the section being read.
  var toc = $(".toc");
  if (toc && "IntersectionObserver" in window) {
    var links = {};
    $all("a", toc).forEach(function (a) { links[a.getAttribute("href").slice(1)] = a; });
    var current = null;
    var observer = new IntersectionObserver(function (entries) {
      entries.forEach(function (en) {
        if (!en.isIntersecting || !links[en.target.id]) return;
        if (current) current.classList.remove("is-active");
        current = links[en.target.id];
        current.classList.add("is-active");
        if (toc.scrollWidth > toc.clientWidth) {
          toc.scrollLeft = current.offsetLeft - toc.clientWidth / 2 + current.offsetWidth / 2;
        }
      });
    }, { rootMargin: "-20% 0px -70% 0px" });
    Object.keys(links).forEach(function (id) {
      var el = document.getElementById(id);
      if (el) observer.observe(el);
    });
  }
})();
