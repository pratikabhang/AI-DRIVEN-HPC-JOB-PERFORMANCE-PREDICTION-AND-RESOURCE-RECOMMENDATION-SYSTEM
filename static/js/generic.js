/* Progress polling for profiling campaigns and job pages (no inline script: CSP-safe). */
(function () {
  function post(url) { return fetch(url, {method: "POST", headers: {"Content-Type": "application/json"}, body: "{}"}).then(function (r) { return r.json(); }); }
  var bar = document.getElementById("campaign-bar");
  if (bar) {
    var set = function (d, m) { bar.style.width = Math.min(100, m ? (100 * d / m) : 0) + "%"; };
    set(+bar.dataset.done, +bar.dataset.max);
    var box = document.getElementById("campaign");
    if (box && box.dataset.running === "1") {
      var t = setInterval(function () {
        fetch("/api/v2/apps/" + box.dataset.app + "/campaign").then(function (r) { return r.json(); }).then(function (j) {
          if (!j.campaign) return;
          document.getElementById("campaign-msg").textContent = j.campaign.message || "";
          document.getElementById("campaign-log").textContent = j.campaign.log || "";
          set(j.campaign.done_runs, j.campaign.max_runs);
          if (!j.running) { clearInterval(t); location.reload(); }
        });
      }, 3000);
    }
  }
  var job = document.getElementById("jobinfo");
  if (job && job.dataset.finished === "0") {
    var t2 = setInterval(function () {
      post("/api/v2/jobs/" + job.dataset.job + "/refresh").then(function (j) {
        if (j.finished) { clearInterval(t2); location.reload(); }
        else if (j.state) document.getElementById("jobstate").textContent = j.state;
      });
    }, 3000);
  }
})();
