/* Mock D: the map files to load (loaded by ../../mock-d-dashboard.html).
 *
 * Each file in this folder registers one map in window.MOCKD_DATA.maps. To add a map, put its
 * file here and add its name to MAP_FILES; the converters in ../tools do both. A missing file
 * only means its scenes get the plain straight road.
 */
(function () {
  var MAP_FILES = ["carla_town06.js", "nuplan_las_vegas.js"];
  window.MOCKD_DATA = window.MOCKD_DATA || {};
  window.MOCKD_DATA.maps = window.MOCKD_DATA.maps || [];
  // file:// pages cannot list a folder or fetch JSON, so the files are added as parser-blocking scripts.
  var here = document.currentScript.src.replace(/[^/]*$/, "");
  for (var i = 0; i < MAP_FILES.length; i++) document.write('<script src="' + here + MAP_FILES[i] + '"><\/script>');
})();
