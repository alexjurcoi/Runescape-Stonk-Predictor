// zz_header_sort.js - click anywhere on a table's column header to sort by it
// (Dash's tables otherwise only sort when you hit the small arrow icon).
// Dash loads every .js file in assets/ automatically.
(function () {
  function sortFromHeader(event) {
    var target = event.target;
    if (!target || !target.closest) return;
    var header = target.closest("th");
    if (!header || !header.closest(".dash-table-container")) return;   // only Dash tables
    if (target.closest(".column-header--sort")) return;   // the arrow itself already sorts
    var arrow = header.querySelector(".column-header--sort");
    if (arrow) {
      event.preventDefault();
      arrow.dispatchEvent(new MouseEvent("click", {bubbles: true, cancelable: true, view: window}));
    }
  }
  // capture phase: runs before anything inside the table can stop the click
  document.addEventListener("click", sortFromHeader, true);
})();
