/**
 * EDCA A4/A5 Google Apps Script engine — draft integration
 *
 * Source: legacy scripts supplied by the project owner on 2026-10-19.
 * This file is an Apps Script artifact, not yet called by the Python EDCA
 * engine. Paste it into a bound Google Sheets Apps Script project to use it.
 *
 * Secrets: configure ORS_KEY in that project's Script Properties. No API key
 * is stored in this repository.
 *
 * Required sheet tabs vary by function: Ports and Terminals List, A4_EF,
 * input_supply_data, A5_Project, A5_Floors, A5_EF, A5_Prelim,
 * A5_Material_Factors, and A5_Waste.
 */

/***** === CONFIG YOU CAN EDIT (lives with the script) === *****/
// Thresholds & fallbacks (tune via params JSON too)
var A4_DEFAULTS = {
  truck_short_haul_cutoff_mi: 300,    // all-truck if OD < this
  rail_min_linehaul_mi: 200,          // only use rail if rail leg >= this
  max_dray_mi_each_side: 50,          // max truck distance to/from rail to consider rail
  inland_port_to_rail_switch_mi: 150, // prefer rail between site and port if inland >= this
  rail_circuity: 1.45,                // rail GC fallback
  truck_circuity: 1.10,               // truck GC fallback
  ocean_circuity: 1.00,               // ocean GC fallback
  port_candidates_each_side: 3        // try k nearest origin ports × k nearest destination ports
};

/***** === BROADER TYPE MATCHERS === *****/
var RX = {
  containerPort: /\b(container|seaport|sea\s*port|marine(?:\s*terminal)?|container\s*terminal|port)\b/i,
  railNode:      /\b(rail|railroad|rr|intermodal|imx|ramp|yard|railyard|railhead|icd|dry\s*port|inland\s*port)\b/i
};

/***** === DATA LOADERS & NEAREST HELPERS === *****/
function loadPortsFromSheetOrFallback() {
  var TAB_NAME = 'Ports and Terminals List';
  try {
    // 1) Try the current spreadsheet first (works best for custom functions)
    var active = SpreadsheetApp.getActive();
    var sheet = active ? active.getSheetByName(TAB_NAME) : null;

    // 2) If not present, try the external sheet ID (one-time auth required)
    if (!sheet) {
      var SHEET_ID = '1o1aQG64TzNyvzdY1-P7_MVsCgc7dzvbhitJF0kxetVc';
      var ss = SpreadsheetApp.openById(SHEET_ID);
      sheet = ss.getSheetByName(TAB_NAME);
    }
    if (!sheet) throw new Error('Tab "'+TAB_NAME+'" not found');

    var values = sheet.getDataRange().getValues();
    if (values.length < 2) return [];

    // Map header names to indices
    var header = values[0].map(function(h){ return String(h).trim().toLowerCase(); });
    var idxId   = header.indexOf('id');
    var idxType = header.indexOf('type');
    var idxLat  = header.indexOf('lat');
    var idxLng  = header.indexOf('lng');
    var idxName = header.indexOf('name'); // optional

    if (idxId < 0 || idxType < 0 || idxLat < 0 || idxLng < 0)
      throw new Error('Sheet must have columns: id, type, lat, lng (optional: name)');

    // Build array of objects
    var out = [];
    for (var i=1;i<values.length;i++){
      var row  = values[i];
      var id   = String(row[idxId]||'').trim();
      var type = String(row[idxType]||'').trim();
      var lat  = Number(row[idxLat]);
      var lng  = Number(row[idxLng]);
      var name = (idxName>=0 ? String(row[idxName]||'').trim() : '') || id;
      if (!id || !type || isNaN(lat) || isNaN(lng)) continue;
      out.push({ id:id, name:name, type:type, lat:lat, lng:lng });
    }
    return out;

  } catch (err) {
    // 3) Last resort: allow a JSON blob in Script Properties under A4_PORTS_JSON
    try {
      var blob = PropertiesService.getScriptProperties().getProperty('A4_PORTS_JSON');
      if (blob) return JSON.parse(blob);
    } catch(e){}
    Logger.log('Error loading ports: '+err);
    return [];
  }
}

function _isNorthAmerica(lat,lng){
  return lat>=7 && lat<=83 && lng>=-170 && lng<=-52;
}

function _havMiles(lat1, lon1, lat2, lon2) {
  var R = 6371000, toR = Math.PI/180;
  var dphi = (lat2-lat1)*toR, dlmb = (lon2-lon1)*toR;
  var a = Math.sin(dphi/2)*Math.sin(dphi/2) + Math.cos(lat1*toR)*Math.cos(lat2*toR)*Math.sin(dlmb/2)*Math.sin(dlmb/2);
  return (R * 2 * Math.atan2(Math.sqrt(a), Math.sqrt(1-a))) * 0.000621371;
}

function _nearestByType(lat, lng, typeRegex) {
  var pts = loadPortsFromSheetOrFallback();
  if (!pts.length) return null;
  var rx = (typeRegex instanceof RegExp) ? typeRegex : new RegExp(String(typeRegex||'.*'), 'i');
  var best = null, bd = Infinity;
  for (var i=0;i<pts.length;i++){
    var p = pts[i];
    var t = String(p.type||'');
    if (!rx.test(t)) continue;
    var d = _havMiles(lat, lng, p.lat, p.lng);
    if (d < bd) { bd = d; best = p; }
  }
  return best;
}

function _kNearestByType(lat,lng, typeRegex, k){
  var pts = loadPortsFromSheetOrFallback();
  if (!pts.length) return [];
  var rx = (typeRegex instanceof RegExp) ? typeRegex : new RegExp(String(typeRegex||'.*'), 'i');
  var arr = [];
  for (var i=0;i<pts.length;i++){
    var p = pts[i];
    var t = String(p.type||'');
    if (!rx.test(t)) continue;
    arr.push({p:p, d:_havMiles(lat,lng,p.lat,p.lng)});
  }
  arr.sort(function(a,b){ return a.d - b.d; });
  var n = Math.max(1, k||1), out = [];
  for (var j=0;j<Math.min(n, arr.length); j++) out.push(arr[j].p);
  return out;
}

function _nearestContainerPort(lat,lng){ return _nearestByType(lat,lng, RX.containerPort); }
function _kNearestContainerPorts(lat,lng,k){ return _kNearestByType(lat,lng, RX.containerPort, k); }
function _nearestRailNode(lat,lng){ return _nearestByType(lat,lng, RX.railNode); }

/***** === TRUCK DISTANCE with fallbacks (ORS → OSRM → GCD×k) === *****/
function TRUCK_MILES(startLat, startLng, endLat, endLng, cfg) {
  if (Math.abs(startLat - endLat) < 1e-8 && Math.abs(startLng - endLng) < 1e-8) {
    return { miles: 0, method: 'zero' };
  }
  // 1) ORS (needs ORS_KEY in Script Properties)
  try {
    var key = PropertiesService.getScriptProperties().getProperty('ORS_KEY');
    if (key) {
      var url = 'https://api.openrouteservice.org/v2/directions/driving-hgv/json';
      var payload = { coordinates: [[startLng, startLat],[endLng, endLat]] };
      var res = UrlFetchApp.fetch(url, {
        method: 'post',
        contentType: 'application/json',
        payload: JSON.stringify(payload),
        headers: { 'Authorization': key },
        muteHttpExceptions: true
      });
      if (res.getResponseCode() === 200) {
        var body = JSON.parse(res.getContentText());
        var meters = body.routes[0].summary.distance;
        return { miles: meters * 0.000621371, method: 'ORS' };
      }
    }
  } catch(e){ /* fall through */ }
  // 2) OSRM demo
  try {
    var osrm = 'https://router.project-osrm.org/route/v1/driving/'
      + startLng+','+startLat+';'+endLng+','+endLat+'?overview=false';
    var r = UrlFetchApp.fetch(osrm, {muteHttpExceptions:true});
    if (r.getResponseCode()===200) {
      var j = JSON.parse(r.getContentText());
      if (j.code==='Ok' && j.routes && j.routes[0]) {
        return { miles: j.routes[0].distance * 0.000621371, method: 'OSRM' };
      }
    }
  } catch(e){ /* fall through */ }
  // 3) GC × circuity
  var tc = (cfg && typeof cfg.truck_circuity==='number') ? cfg.truck_circuity : A4_DEFAULTS.truck_circuity;
  return { miles: _havMiles(startLat,startLng,endLat,endLng) * tc, method: 'GCD*circ' };
}

/***** === RAIL MILES: FRA default, then Amtrak, then GCD×k === *****/
function RAIL_MILES(aLat,aLng,bLat,bLng,cfg){
  try {
    if (typeof FRA_RAIL_MILES === 'function') {
      var r = FRA_RAIL_MILES(aLat,aLng,bLat,bLng);
      if (typeof r === 'number' && isFinite(r) && r>0) return {ok:true, miles:r, method:'FRA'};
    }
  } catch(e){}
  try {
    if (typeof AMTRAK_RAIL_MILES === 'function') {
      var r2 = AMTRAK_RAIL_MILES(aLat,aLng,bLat,bLng);
      if (typeof r2 === 'number' && isFinite(r2) && r2>0) return {ok:true, miles:r2, method:'AMTRAK'};
    }
  } catch(e){}
  var rc = (cfg && typeof cfg.rail_circuity==='number') ? cfg.rail_circuity : A4_DEFAULTS.rail_circuity;
  return {ok:true, miles:_havMiles(aLat,aLng,bLat,bLng)*rc, method:'GCD*circ'};
}

/***** === PARAM MERGE === *****/
function _mergeParams(paramsJSON) {
  var cfg = JSON.parse(JSON.stringify(A4_DEFAULTS));
  if (!paramsJSON) return cfg;
  try {
    var p = (typeof paramsJSON === 'string') ? JSON.parse(paramsJSON) : paramsJSON;
    for (var k in p) if (p.hasOwnProperty(k)) cfg[k] = p[k];
  } catch(e) { /* ignore bad JSON; keep defaults */ }
  return cfg;
}

/***** === DIAGNOSTICS (sheet-callable) === */
/** @customfunction */
function A4_PORTS_SUMMARY() {
  var pts = loadPortsFromSheetOrFallback();
  var rows = [['count_all','count_container_ports','count_rail_nodes']];
  var cPorts = pts.filter(function(p){ return RX.containerPort.test(String(p.type||'')); }).length;
  var rails  = pts.filter(function(p){ return RX.railNode.test(String(p.type||'')); }).length;
  rows.push([pts.length, cPorts, rails]);
  return rows;
}

/** @customfunction */
function A4_PORTS_PEEK(k) {
  var pts = loadPortsFromSheetOrFallback();
  var n = Math.max(1, Number(k||10));
  var out = [['id','name','type','lat','lng']];
  pts.slice(0,n).forEach(function(p){ out.push([p.id,p.name,p.type,p.lat,p.lng]); });
  return out;
}

/** @customfunction */
function DIAG_NEAREST_RAIL(lat, lng, k){
  var ks = _kNearestByType(lat, lng, RX.railNode, k||5);
  var out = [['Name','Lat','Lng','Miles away']];
  for (var i=0;i<ks.length;i++){
    var p = ks[i];
    out.push([p.name, p.lat, p.lng, Math.round(_havMiles(lat,lng,p.lat,p.lng)*10)/10]);
  }
  return out;
}

/** @customfunction */
function DIAG_RAIL_REASON(startLat,startLng,endLat,endLng, paramsJSON){
  var cfg = _mergeParams(paramsJSON);
  var a = _nearestByType(startLat,startLng, RX.railNode);
  var b = _nearestByType(endLat,endLng,   RX.railNode);
  var rows = [['Key','Value']];
  rows.push(['gcOD (mi)', Math.round(_havMiles(startLat,startLng,endLat,endLng)*10)/10]);
  rows.push(['rail_min_linehaul_mi', cfg.rail_min_linehaul_mi]);
  rows.push(['max_dray_mi_each_side', cfg.max_dray_mi_each_side]);
  rows.push(['Has origin rail node?', !!a]);
  rows.push(['Has dest rail node?', !!b]);
  if (a) rows.push(['Origin→rail dray (mi)', Math.round(TRUCK_MILES(startLat,startLng,a.lat,a.lng,cfg).miles*10)/10]);
  if (b) rows.push(['Rail→dest dray (mi)', Math.round(TRUCK_MILES(b.lat,b.lng,endLat,endLng,cfg).miles*10)/10]);
  return rows;
}

/***** === OVERSEAS CHAIN BUILDER (for port pair evaluation) === *****/
function _buildOverseasChain(origin, dest, portA, portB, cfg){
  // origin/portA/portB/dest are {name,lat,lng}. Returns {legs:[...], total}
  var legs = [];
  function leg(mode, from, to, miles, method, notes){
    if (!from || !to) return;
    if (!isFinite(miles) || miles < 0.1) return; // skip ~zero legs
    legs.push({mode:mode, from:from, to:to, miles:miles, method:method||'', notes:notes||''});
  }
  function pt(name,lat,lng){ return {name:String(name||'Point'), lat:lat, lng:lng}; }

  // ---------- PRE-SEA ----------
  var originToPortA_GC = _havMiles(origin.lat,origin.lng, portA.lat,portA.lng);
  var useRailPre = originToPortA_GC >= cfg.inland_port_to_rail_switch_mi;

  if (useRailPre) {
    var railNodeA = _nearestRailNode(origin.lat,origin.lng);
    var railNodeNearPortA = _nearestRailNode(portA.lat,portA.lng);
    if (railNodeA && railNodeNearPortA) {
      var t1 = TRUCK_MILES(origin.lat,origin.lng, railNodeA.lat,railNodeA.lng, cfg);
      if (t1.miles <= cfg.max_dray_mi_each_side) {
        leg('truck-pre', origin, pt(railNodeA.name,railNodeA.lat,railNodeA.lng), t1.miles, t1.method, 'dray to rail');
        var r1 = RAIL_MILES(railNodeA.lat,railNodeA.lng, railNodeNearPortA.lat,railNodeNearPortA.lng, cfg);
        leg('rail', pt(railNodeA.name,railNodeA.lat,railNodeA.lng), pt(railNodeNearPortA.name,railNodeNearPortA.lat,railNodeNearPortA.lng), r1.miles, r1.method, 'to seaport region');
        var t2 = TRUCK_MILES(railNodeNearPortA.lat,railNodeNearPortA.lng, portA.lat,portA.lng, cfg);
        if (t2.miles <= cfg.max_dray_mi_each_side) {
          leg('truck-pre', pt(railNodeNearPortA.name,railNodeNearPortA.lat,railNodeNearPortA.lng), portA, t2.miles, t2.method, 'dray to port');
        } else {
          legs = []; // reset pre-sea legs → direct truck
          var tDir = TRUCK_MILES(origin.lat,origin.lng, portA.lat,portA.lng, cfg);
          leg('truck-pre', origin, portA, tDir.miles, tDir.method, 'direct to port (dray too large for rail)');
        }
      } else {
        var tDir2 = TRUCK_MILES(origin.lat,origin.lng, portA.lat,portA.lng, cfg);
        leg('truck-pre', origin, portA, tDir2.miles, tDir2.method, 'direct to port (dray too large for rail)');
      }
    } else {
      var tDir3 = TRUCK_MILES(origin.lat,origin.lng, portA.lat,portA.lng, cfg);
      leg('truck-pre', origin, portA, tDir3.miles, tDir3.method, 'no rail nodes near origin/port');
    }
  } else {
    var tPre = TRUCK_MILES(origin.lat,origin.lng, portA.lat,portA.lng, cfg);
    leg('truck-pre', origin, portA, tPre.miles, tPre.method, 'to origin port');
  }

  // ---------- SEA ----------
  var seaMiles = _havMiles(portA.lat,portA.lng, portB.lat,portB.lng) * cfg.ocean_circuity;
  leg('ocean', portA, portB, seaMiles, 'GCD*circ', 'port-to-port');

  // ---------- POST-SEA ----------
  var portBToDest_GC = _havMiles(portB.lat,portB.lng, dest.lat,dest.lng);
  var useRailPost = portBToDest_GC >= cfg.inland_port_to_rail_switch_mi;

  if (useRailPost) {
    var railNodeNearPortB = _nearestRailNode(portB.lat,portB.lng);
    var railNodeZ = _nearestRailNode(dest.lat,dest.lng);
    if (railNodeNearPortB && railNodeZ) {
      var t3 = TRUCK_MILES(portB.lat,portB.lng, railNodeNearPortB.lat,railNodeNearPortB.lng, cfg);
      if (t3.miles <= cfg.max_dray_mi_each_side) {
        leg('truck-post', portB, pt(railNodeNearPortB.name,railNodeNearPortB.lat,railNodeNearPortB.lng), t3.miles, t3.method, 'dray to rail');
        var r2 = RAIL_MILES(railNodeNearPortB.lat,railNodeNearPortB.lng, railNodeZ.lat,railNodeZ.lng, cfg);
        leg('rail', pt(railNodeNearPortB.name,railNodeNearPortB.lat,railNodeNearPortB.lng), pt(railNodeZ.name,railNodeZ.lat,railNodeZ.lng), r2.miles, r2.method, 'post-port linehaul');
        var t4 = TRUCK_MILES(railNodeZ.lat,railNodeZ.lng, dest.lat,dest.lng, cfg);
        if (t4.miles <= cfg.max_dray_mi_each_side) {
          leg('truck-post', pt(railNodeZ.name,railNodeZ.lat,railNodeZ.lng), dest, t4.miles, t4.method, 'final dray');
        } else {
          var tDirect = TRUCK_MILES(portB.lat,portB.lng, dest.lat,dest.lng, cfg);
          leg('truck-post', portB, dest, tDirect.miles, tDirect.method, 'direct from port (final dray too large)');
        }
      } else {
        var tDirect2 = TRUCK_MILES(portB.lat,portB.lng, dest.lat,dest.lng, cfg);
        leg('truck-post', portB, dest, tDirect2.miles, tDirect2.method, 'direct from port (dray too large for rail)');
      }
    } else {
      var tPost = TRUCK_MILES(portB.lat,portB.lng, dest.lat,dest.lng, cfg);
      leg('truck-post', portB, dest, tPost.miles, tPost.method, 'no rail nodes near port/dest');
    }
  } else {
    var tPost2 = TRUCK_MILES(portB.lat,portB.lng, dest.lat,dest.lng, cfg);
    leg('truck-post', portB, dest, tPost2.miles, tPost2.method, 'port to site');
  }

  var total = 0;
  for (var i=0;i<legs.length;i++){ total += (legs[i].miles||0); }
  return {legs: legs, total: total};
}

/***** === MAIN ORCHESTRATOR === *****/
/**
 * Returns A4 legs as a spill table: one row per leg with miles by mode.
 * Legs: truck-pre, ocean, rail, truck-post, truck (some may be omitted).
 *
 * @param {number} startLat
 * @param {number} startLng
 * @param {number} endLat
 * @param {number} endLng
 * @param {string|Object} [paramsJSON]
 * @return {Array[]} table rows
 * @customfunction
 */
function A4_SEGMENTS(startLat, startLng, endLat, endLng, paramsJSON) {
  var cfg = _mergeParams(paramsJSON);
  var rows = [];
  var header = ['Leg','Mode','FromName','FromLat','FromLng','ToName','ToLat','ToLng','Miles','Method','Notes'];
  rows.push(header);
  var legN = 1;

  function pushLeg(mode, from, to, miles, method, notes){
    if (!from || !to) return;
    var m = Math.round((miles||0)*10)/10;
    if (m < 0.1) return; // skip ~zero-length legs
    rows.push([String(legN++), mode,
      from.name, from.lat, from.lng,
      to.name,   to.lat,   to.lng,
      m, method, notes||'' ]);
  }
  function pt(name, lat, lng){ return {name:String(name||'Point'), lat:lat, lng:lng}; }

  var origin = pt('Origin', startLat, startLng);
  var dest   = pt('Destination', endLat, endLng);
  var overseas = _isNorthAmerica(startLat,startLng) !== _isNorthAmerica(endLat,endLng);

  // === OVERSEAS WORKFLOW (multi-port selection) ===
  if (overseas) {
    var k = Math.max(1, Number(cfg.port_candidates_each_side||1));
    var originPorts = _kNearestContainerPorts(startLat,startLng,k);
    var destPorts   = _kNearestContainerPorts(endLat,endLng,k);

    if (!originPorts.length || !destPorts.length) {
      var tAll = TRUCK_MILES(origin.lat,origin.lng,dest.lat,dest.lng,cfg);
      pushLeg('truck', origin, dest, tAll.miles, tAll.method, 'No ports configured');
      return rows;
    }

    // Evaluate all k × k combos and pick the cheapest chain by total miles
    var best = null;
    for (var i=0;i<originPorts.length;i++){
      var pA = originPorts[i];
      var portA = {name:pA.name, lat:pA.lat, lng:pA.lng};
      for (var j=0;j<destPorts.length;j++){
        var pB = destPorts[j];
        var portB = {name:pB.name, lat:pB.lat, lng:pB.lng};
        var chain = _buildOverseasChain(origin, dest, portA, portB, cfg);
        if (!best || chain.total < best.total) {
          best = {chain:chain, a:portA, b:portB};
        }
      }
    }

    // Emit the winning chain
    for (var L=0; L<best.chain.legs.length; L++){
      var leg = best.chain.legs[L];
      rows.push([
        String(L+1),
        leg.mode,
        leg.from.name, leg.from.lat, leg.from.lng,
        leg.to.name,   leg.to.lat,   leg.to.lng,
        Math.round(leg.miles*10)/10,
        leg.method,
        leg.notes
      ]);
    }
    return rows;
  }

  // === DOMESTIC (overland) WORKFLOW ===
  var gcOD = _havMiles(origin.lat,origin.lng,dest.lat,dest.lng);
  if (gcOD < cfg.truck_short_haul_cutoff_mi) {
    var t = TRUCK_MILES(origin.lat,origin.lng,dest.lat,dest.lng,cfg);
    pushLeg('truck', origin, dest, t.miles, t.method, '< short-haul cutoff');
    return rows;
  }

  // Try rail if long enough & dray feasible both sides
  if (gcOD >= cfg.rail_min_linehaul_mi) {
    var nodeA = _nearestRailNode(origin.lat,origin.lng);
    var nodeB = _nearestRailNode(dest.lat,dest.lng);
    if (nodeA && nodeB) {
      var tA = TRUCK_MILES(origin.lat,origin.lng, nodeA.lat,nodeA.lng, cfg);
      var tB = TRUCK_MILES(nodeB.lat,nodeB.lng, dest.lat,dest.lng, cfg);
      if (tA.miles <= cfg.max_dray_mi_each_side && tB.miles <= cfg.max_dray_mi_each_side) {
        pushLeg('truck-pre', origin, pt(nodeA.name,nodeA.lat,nodeA.lng), tA.miles, tA.method, 'dray to rail');
        var rMain = RAIL_MILES(nodeA.lat,nodeA.lng, nodeB.lat,nodeB.lng, cfg);
        pushLeg('rail', pt(nodeA.name,nodeA.lat,nodeA.lng), pt(nodeB.name,nodeB.lat,nodeB.lng), rMain.miles, rMain.method, 'linehaul');
        pushLeg('truck-post', pt(nodeB.name,nodeB.lat,nodeB.lng), dest, tB.miles, tB.method, 'final dray');
        return rows;
      }
    }
  }

  // Fallback: all-truck
  var tAll2 = TRUCK_MILES(origin.lat,origin.lng,dest.lat,dest.lng,cfg);
  pushLeg('truck', origin, dest, tAll2.miles, tAll2.method, 'rail not used');
  return rows;
}

/**
 * Returns miles for a single leg so you can place outputs wherever you want.
 * legName: "truck-pre", "ocean", "rail", "truck-post" or "truck"
 *
 * @customfunction
 */
function A4_LEG_MILES(startLat, startLng, endLat, endLng, legName, paramsJSON){
  var table = A4_SEGMENTS(startLat,startLng,endLat,endLng, paramsJSON);
  var want = String(legName||'').toLowerCase();
  var total = 0;
  for (var i=1;i<table.length;i++){
    var mode = String(table[i][1]||'').toLowerCase();
    if (mode === want) total += Number(table[i][8]||0);
  }
  return Math.round(total*10)/10;
}

/********* A4 JOB RUNNER + SCHEDULING *********/
function onOpen() {
  SpreadsheetApp.getUi()
    .createMenu('A4 Tools')
    .addItem('Cache ports now', 'A4_CACHE_PORTS_FROM_ID')  // <-- add this
    .addItem('Clear ports cache', 'A4_CLEAR_PORTS_CACHE')   // <-- and this
    .addSeparator()
    .addItem('Schedule: every 15 minutes', 'A4_SCHEDULE_EVERY_15_MIN')
    .addItem('Schedule: hourly', 'A4_SCHEDULE_HOURLY')
    .addItem('Schedule: 4× per day', 'A4_SCHEDULE_4X')
    .addItem('Remove all schedules', 'A4_CLEAR_SCHEDULES')
    .addToUi();
}


/**
 * Reads rows from A4Jobs and writes leg miles to the specified cells.
 * Safe to run via menu or time-driven trigger.
 */
function A4_RUN_ALL_JOBS() {
  var lock = LockService.getScriptLock();
  if (!lock.tryLock(30000)) throw new Error('Busy; try again shortly.');
  try {
    var ss = SpreadsheetApp.getActive();
    var sh = ss.getSheetByName('A4Jobs');
    if (!sh) throw new Error('Missing "A4Jobs" sheet.');
    var data = sh.getDataRange().getValues();
    if (data.length < 2) return;
    var head = data[0];
    var idx = {};
    var cols = ['id','startLat','startLng','endLat','endLng','paramsJSON',
                'out_truck_pre','out_ocean','out_rail','out_truck_post','out_total'];
    for (var c=0;c<cols.length;c++){ idx[cols[c]] = head.indexOf(cols[c]); }

    for (var r = 1; r < data.length; r++) {
      var row = data[r];
      if (row[idx.startLat]===''||row[idx.startLng]===''||row[idx.endLat]===''||row[idx.endLng]==='') continue;

      var startLat = Number(row[idx.startLat]);
      var startLng = Number(row[idx.startLng]);
      var endLat   = Number(row[idx.endLat]);
      var endLng   = Number(row[idx.endLng]);
      var params   = row[idx.paramsJSON] ? String(row[idx.paramsJSON]) : null;

      var table = A4_SEGMENTS(startLat, startLng, endLat, endLng, params);

      var milesByMode = { 'truck-pre':0, 'ocean':0, 'rail':0, 'truck-post':0, 'truck':0 };
      for (var i = 1; i < table.length; i++) {
        var mode = String(table[i][1] || '').toLowerCase();
        var miles = Number(table[i][8] || 0);
        if (milesByMode.hasOwnProperty(mode)) milesByMode[mode] += miles;
      }
      var total = milesByMode['truck-pre'] + milesByMode['ocean'] + milesByMode['rail'] + milesByMode['truck-post'] + milesByMode['truck'];

      function writeIf(cellA1, val) {
        if (!cellA1) return;
        try { ss.getRange(cellA1).setValue(Math.round(val*10)/10); } catch(e) {/* ignore bad refs */}
      }
      writeIf(row[idx.out_truck_pre], milesByMode['truck-pre']);
      writeIf(row[idx.out_ocean],     milesByMode['ocean']);
      writeIf(row[idx.out_rail],      milesByMode['rail']);
      writeIf(row[idx.out_truck_post],milesByMode['truck-post']);
      writeIf(row[idx.out_total],     total);
    }
  } finally {
    lock.releaseLock();
  }
}

/********* SCHEDULING HELPERS *********/
function A4_SCHEDULE_EVERY_15_MIN(){ A4__createTimeTrigger('every15'); }
function A4_SCHEDULE_HOURLY(){      A4__createTimeTrigger('hourly'); }
function A4_SCHEDULE_4X(){          A4__createTimeTrigger('every6h'); }
function A4_CLEAR_SCHEDULES(){      A4__clearTimeTriggers(); }

function A4__createTimeTrigger(preset) {
  A4__clearTimeTriggers();
  var t = ScriptApp.newTrigger('A4_RUN_ALL_JOBS').timeBased();
  if (preset === 'every15') t.everyMinutes(15);
  else if (preset === 'hourly') t.everyHours(1);
  else if (preset === 'every6h') t.everyHours(6);
  t.create();
  SpreadsheetApp.getActive().toast('Scheduled A4 runner: '+preset);
}

function A4__clearTimeTriggers() {
  var all = ScriptApp.getProjectTriggers();
  all.forEach(function(tr){
    if (tr.getHandlerFunction() === 'A4_RUN_ALL_JOBS') ScriptApp.deleteTrigger(tr);
  });
  SpreadsheetApp.getActive().toast('Removed A4 schedules');
}

/** Run once from the editor to grant Spreadsheet/UrlFetch scopes if needed */
function A4_AUTH_ONCE(){
  SpreadsheetApp.openById('1o1aQG64TzNyvzdY1-P7_MVsCgc7dzvbhitJF0kxetVc');
  UrlFetchApp.fetch('https://httpbin.org/get');
}

/***** CACHE HELPERS (add these) *****/
function A4_CACHE_PORTS_FROM_ID(){
  // Run from menu once. Authorizes Drive & caches ports JSON.
  var SHEET_ID = '1o1aQG64TzNyvzdY1-P7_MVsCgc7dzvbhitJF0kxetVc';
  var TAB_NAME = 'Ports and Terminals List';

  var ss = SpreadsheetApp.openById(SHEET_ID);
  var sh = ss.getSheetByName(TAB_NAME);
  if (!sh) throw new Error('Tab "'+TAB_NAME+'" not found');

  var values = sh.getDataRange().getValues();
  if (values.length < 2) throw new Error('No data in ports sheet');

  var header = values[0].map(function(h){ return String(h).trim().toLowerCase(); });
  var idxId   = header.indexOf('id');
  var idxType = header.indexOf('type');
  var idxLat  = header.indexOf('lat');
  var idxLng  = header.indexOf('lng');
  var idxName = header.indexOf('name');

  if (idxId < 0 || idxType < 0 || idxLat < 0 || idxLng < 0)
    throw new Error('Sheet must have columns: id, type, lat, lng (optional: name)');

  var out = [];
  for (var i=1;i<values.length;i++){
    var row  = values[i];
    var id   = String(row[idxId]||'').trim();
    var type = String(row[idxType]||'').trim();
    var lat  = Number(row[idxLat]);
    var lng  = Number(row[idxLng]);
    var name = (idxName>=0 ? String(row[idxName]||'').trim() : '') || id;
    if (!id || !type || isNaN(lat) || isNaN(lng)) continue;
    out.push({ id:id, name:name, type:type, lat:lat, lng:lng });
  }
  PropertiesService.getScriptProperties().setProperty('A4_PORTS_JSON', JSON.stringify(out));
  SpreadsheetApp.getActive().toast('Cached '+out.length+' ports.');
}

function A4_CLEAR_PORTS_CACHE(){
  PropertiesService.getScriptProperties().deleteProperty('A4_PORTS_JSON');
  SpreadsheetApp.getActive().toast('Cleared ports cache.');
}

/***** MENU HOOKS (add these items to your existing onOpen) *****/
// In your onOpen(), append:
  // .addItem('Cache ports now', 'A4_CACHE_PORTS_FROM_ID')
  // .addItem('Clear ports cache', 'A4_CLEAR_PORTS_CACHE')

/***** SAFER LOADER (replace your current loadPortsFromSheetOrFallback with this) *****/
/* Uses the consolidated loader defined above. */
function SUPPLY_GEOCODE_ALL(sheetName) {
  sheetName = sheetName || 'input_supply_data';
  var sh = SpreadsheetApp.getActive().getSheetByName(sheetName);
  if (!sh) throw new Error('Sheet "'+sheetName+'" not found.');
  var v = sh.getDataRange().getValues(); if (v.length<2) return 0;
  var head = v[0].map(String);
  function idx(n){ var i=head.indexOf(n); if (i<0) throw new Error('Missing column: '+n); return i; }
  var iAddr=idx('Address'), iCity=idx('City'), iState=idx('State'), iPost=idx('Postal'), iCountry=idx('Country');
  var iLat=idx('Lat'), iLng=idx('Lng');
  var cache = _geoCacheLoad();
  var updates = [];
  for (var r=1; r<v.length; r++) {
    var row = v[r];
    if (Number(row[iLat]) && Number(row[iLng])) continue; // already set
    var addr = [row[iAddr],row[iCity],row[iState],row[iPost],row[iCountry]].filter(String).join(', ').trim();
    if (!addr) continue;
    var key = addr.toLowerCase();
    var loc = cache[key] || _geocode(addr);
    if (loc) {
      cache[key] = loc;
      updates.push({r:r+1, lat:loc.lat, lng:loc.lng});
    }
    Utilities.sleep(120); // be polite
  }
  // write back
  updates.forEach(function(u){
    sh.getRange(u.r, iLat+1).setValue(u.lat);
    sh.getRange(u.r, iLng+1).setValue(u.lng);
  });
  _geoCacheSave(cache);
  return updates.length;
}
function _geocode(addr) {
  try {
    var res = Maps.newGeocoder().geocode(addr);
    var results = res && res.results;
    if (results && results.length) {
      var g = results[0].geometry.location;
      return {lat: g.lat, lng: g.lng};
    }
  } catch(e){}
  return null;
}
function _geoCacheLoad(){
  try { var s = PropertiesService.getScriptProperties().getProperty('GEO_CACHE'); return s?JSON.parse(s):{}; } catch(e){ return {}; }
}
function _geoCacheSave(obj){
  try { PropertiesService.getScriptProperties().setProperty('GEO_CACHE', JSON.stringify(obj)); } catch(e){}
}
/** Handy cell helpers */
function GEOCODE(address){ var p=_geocode(String(address||'')); return p?[[p.lat,p.lng]]:[['','']]; }
function GEOCODE_LAT(address){ var p=_geocode(String(address||'')); return p?p.lat:''; }
function GEOCODE_LNG(address){ var p=_geocode(String(address||'')); return p?p.lng:''; }

/**
Amtrak passenger-rail distance in miles between the nearest Amtrak stations
OR custom rail nodes (e.g., factory-rail) from A4_Locations, using GTFS feed.
 *
@param {number} startLat
@param {number} startLng
@param {number} endLat
@param {number} endLng
@return {number|string} miles or error text
@customfunction
 */
function AMTRAK_RAIL_MILES(startLat, startLng, endLat, endLng) {
  try {
    var FEED = 'https://content.amtrak.com/content/gtfs/GTFS.zip';
    var zip = UrlFetchApp.fetch(FEED, { muteHttpExceptions: true });
    if (zip.getResponseCode() !== 200) return 'GTFS fetch HTTP ' + zip.getResponseCode();
    var files = Utilities.unzip(zip.getBlob());
    var txt = {};
    files.forEach(function (f) { txt[f.getName().toLowerCase()] = f.getDataAsString(); });
    if (!txt['stops.txt'] || !txt['stop_times.txt'] || !txt['trips.txt'] || !txt['shapes.txt'])
      return 'GTFS missing required files';

    // Helpers
    function csvRows(s) { var rows = Utilities.parseCsv(s); var head = rows.shift(); return { head: head, rows: rows }; }
    function colIdx(head, name) { var i = head.indexOf(name); if (i < 0) throw new Error('Missing ' + name); return i; }
    function toNum(x) { var n = Number(x); return isFinite(n) ? n : null; }
    function hav(lat1, lon1, lat2, lon2) {
      var R = 6371000, toR = Math.PI / 180;
      var dφ = (lat2 - lat1) * toR, dλ = (lon2 - lon1) * toR;
      var a = Math.sin(dφ / 2) ** 2 + Math.cos(lat1 * toR) * Math.cos(lat2 * toR) * Math.sin(dλ / 2) ** 2;
      return (R * 2 * Math.atan2(Math.sqrt(a), Math.sqrt(1 - a))) * 0.000621371; // miles
    }

    // ---- stops.txt ----
    var S = csvRows(txt['stops.txt']);
    var i_sid = colIdx(S.head, 'stop_id'),
      i_slat = colIdx(S.head, 'stop_lat'),
      i_slon = colIdx(S.head, 'stop_lon'),
      i_ltype = S.head.indexOf('location_type'),
      i_parent = S.head.indexOf('parent_station');

    var stations = [];
    var stopToLatLon = {};
    S.rows.forEach(function (r) {
      var lt = i_ltype >= 0 ? r[i_ltype] : '';
      var isStation = (lt === '1');
      var id = r[i_sid];
      var lat = toNum(r[i_slat]), lon = toNum(r[i_slon]);
      if (lat == null || lon == null) return;
      stopToLatLon[id] = [lat, lon];
      if (isStation) stations.push([id, lat, lon]);
    });
    if (!stations.length) {
      stations = S.rows.map(function (r) { return [r[i_sid], toNum(r[i_slat]), toNum(r[i_slon])]; });
    }

    function nearestStation(lat, lon) {
      var best = null, bd = 1e99;
      for (var i = 0; i < stations.length; i++) {
        var s = stations[i]; var d = hav(lat, lon, s[1], s[2]);
        if (d < bd) { bd = d; best = s[0]; }
      }
      return best;
    }

    // ---- NEW: custom rail node support ----
    function loadPortsFromSheetOrFallback() {
      // Replace with actual sheet read
      // Example format: [{id:"NUCOR", type:"factory-rail", lat:..., lng:...}, ...]
      return [];
    }
    function nearestRailNode(lat, lng) {
      var ports = loadPortsFromSheetOrFallback();
      var best = null, bd = Infinity;
      ports.forEach(function (p) {
        if (p.type && p.type.match(/rail/i)) {
          var d = hav(lat, lng, p.lat, p.lng);
          if (d < bd) { bd = d; best = p.id; }
        }
      });
      return best;
    }
    function pickRailNode(lat, lng) {
      var custom = nearestRailNode(lat, lng);
      if (custom) {
        var ports = loadPortsFromSheetOrFallback();
        var p = ports.find(function (x) { return x.id === custom; });
        return { id: custom, lat: p.lat, lng: p.lng, custom: true };
      }
      var gtfs = nearestStation(lat, lng);
      return { id: gtfs, lat: lat, lng: lng, custom: false };
    }

    // Pick A and B
    var nodeA = pickRailNode(startLat, startLng);
    var nodeB = pickRailNode(endLat, endLng);
    if (!nodeA.id || !nodeB.id) return 'No nearby Amtrak stations or rail nodes';

    var stopA = nodeA.custom ? nearestStation(nodeA.lat, nodeA.lng) : nodeA.id;
    var stopB = nodeB.custom ? nearestStation(nodeB.lat, nodeB.lng) : nodeB.id;

    // ---- trips.txt ----
    var T = csvRows(txt['trips.txt']);
    var i_tid = colIdx(T.head, 'trip_id'), i_shape = colIdx(T.head, 'shape_id');
    var tripShape = {};
    T.rows.forEach(function (r) { tripShape[r[i_tid]] = r[i_shape]; });

    // ---- stop_times.txt ----
    var ST = csvRows(txt['stop_times.txt']);
    var i_t_trip = colIdx(ST.head, 'trip_id'),
      i_t_stop = colIdx(ST.head, 'stop_id'),
      i_seq = colIdx(ST.head, 'stop_sequence'),
      i_sdist = ST.head.indexOf('shape_dist_traveled');
    var byStop = { A: [], B: [] };
    ST.rows.forEach(function (r) {
      var sid = r[i_t_stop];
      if (sid === stopA || sid === stopB) {
        byStop[sid === stopA ? 'A' : 'B'].push({
          trip: r[i_t_trip],
          seq: Number(r[i_seq]),
          sdist: i_sdist >= 0 ? Number(r[i_sdist]) : null
        });
      }
    });
    if (!byStop.A.length || !byStop.B.length) return 'Stations not on any Amtrak trip';

    var cand = null;
    outer: for (var i = 0; i < byStop.A.length; i++) {
      var a = byStop.A[i];
      for (var j = 0; j < byStop.B.length; j++) {
        var b = byStop.B[j];
        if (a.trip === b.trip && a.seq < b.seq) { cand = { A: a, B: b }; break outer; }
      }
    }
    if (!cand) return 'No A→B Amtrak trip found';

    if (cand.A.sdist != null && cand.B.sdist != null) {
      var km = Math.abs(cand.B.sdist - cand.A.sdist);
      return km * 0.621371;
    }

    // ---- shapes.txt ----
    var shapeId = tripShape[cand.A.trip];
    var SH = csvRows(txt['shapes.txt']);
    var i_sh_id = colIdx(SH.head, 'shape_id'),
      i_sh_lat = colIdx(SH.head, 'shape_pt_lat'),
      i_sh_lon = colIdx(SH.head, 'shape_pt_lon'),
      i_sh_seq = colIdx(SH.head, 'shape_pt_sequence');
    var pts = [];
    for (var k = 0; k < SH.rows.length; k++) {
      var r = SH.rows[k];
      if (r[i_sh_id] === shapeId) {
        pts.push({ lat: toNum(r[i_sh_lat]), lon: toNum(r[i_sh_lon]), seq: Number(r[i_sh_seq]) });
      }
    }
    if (pts.length < 2) return 'Shape not found';
    pts.sort(function (a, b) { return a.seq - b.seq; });

    // Snap stops (or custom nodes) to nearest shape vertices
    var aLatLon = nodeA.custom ? [nodeA.lat, nodeA.lng] : stopToLatLon[stopA];
    var bLatLon = nodeB.custom ? [nodeB.lat, nodeB.lng] : stopToLatLon[stopB];
    var aIdx = 0, bIdx = pts.length - 1, ad = 1e99, bd = 1e99;
    for (var p = 0; p < pts.length; p++) {
      var dA = hav(aLatLon[0], aLatLon[1], pts[p].lat, pts[p].lon);
      if (dA < ad) { ad = dA; aIdx = p; }
      var dB = hav(bLatLon[0], bLatLon[1], pts[p].lat, pts[p].lon);
      if (dB < bd) { bd = dB; bIdx = p; }
    }
    if (aIdx > bIdx) { var tmp = aIdx; aIdx = bIdx; bIdx = tmp; }

    var miles = 0;
    for (var q = aIdx + 1; q <= bIdx; q++) {
      miles += hav(pts[q - 1].lat, pts[q - 1].lon, pts[q].lat, pts[q].lon);
    }
    return miles || 'Zero length?';
  } catch (e) {
    return 'Error: ' + e.message;
  }
}

// ===== North American Rail shortest path (FRA) =====
// Setup:
// 1) Run FRA_FETCH_AND_CACHE() once in the editor to create fra_network.json.
// 2) Share that file -> "Anyone with the link" (Viewer).
// 3) Put its file ID into FRA_CACHE_PUBLIC_FILE_ID below.
// 4) Use =FRA_RAIL_MILES(startLat,startLng,endLat,endLng) in Sheets.
//
// If limits are hit, returns a conservative fallback (haversine * 1.35).
// ===================================================

var FRA_NODES_URL = 'https://services.arcgis.com/xOi1kZaI0eWDREZv/arcgis/rest/services/NTAD_North_American_Rail_Network_Nodes/FeatureServer/0/query';
var FRA_LINES_URL = 'https://services.arcgis.com/xOi1kZaI0eWDREZv/arcgis/rest/services/NTAD_North_American_Rail_Network_Lines/FeatureServer/0/query';

// >>>>>> PASTE YOUR PUBLIC FILE ID HERE (from Drive sharing link) <<<<<<
//var FRA_CACHE_PUBLIC_FILE_ID = '1UxYITBok6wUBMtIXyrkKZHFSKiYDI-Dt';
function _publicFileUrl() {
  //if (!FRA_CACHE_PUBLIC_FILE_ID || FRA_CACHE_PUBLIC_FILE_ID === '1UxYITBok6wUBMtIXyrkKZHFSKiYDI-Dt') {
  //throw new Error('Set FRA_CACHE_PUBLIC_FILE_ID to the public file ID of fra_network.json.');
  //}
  //return 'https://drive.google.com/uc?export=download&id=' + encodeURIComponent(FRA_CACHE_PUBLIC_FILE_ID);
  return 'https://drive.google.com/uc?export=download&id=1UxYITBok6wUBMtIXyrkKZHFSKiYDI-Dt'
}

// Local filename used by the builder only (DriveApp is allowed there):
var FRA_CACHE_FILE = 'fra_network.json';

// ---------- Runtime/search guards ----------
var SEARCH_HARD_LIMIT_MS = 25000; // per search
var SEARCH_MAX_EXPANSIONS = 50000; // per search
var CORRIDOR_BUFFERS = [25, 50, 100, 200, 400]; // miles
var FALLBACK_DETOUR_FACTOR = 1.35; // only if search fails

// ---------- Fetch guards for builder ----------
var PAGE_SIZE = 2000;
var API_CALL_DELAY_MS = 60;
var BUILD_LOG_EVERY = 5;

// ---------- Utilities ----------
function toQS(obj) {
  if (!obj || typeof obj !== 'object') return '';
  var parts = [];
  var k;
  for (k in obj) {
    if (obj.hasOwnProperty(k)) {
      var v = obj[k];
      parts.push(encodeURIComponent(k) + '=' + encodeURIComponent(v == null ? '' : String(v)));
    }
  }
  return parts.join('&');
}
function hav(lat1, lon1, lat2, lon2) {
  var R = 6371000, toR = Math.PI / 180;
  var dphi = (lat2 - lat1) * toR, dl = (lon2 - lon1) * toR;
  var a = Math.sin(dphi / 2) * Math.sin(dphi / 2) + Math.cos(lat1 * toR) * Math.cos(lat2 * toR) * Math.sin(dl / 2) * Math.sin(dl / 2);
  return (R * 2 * Math.atan2(Math.sqrt(a), Math.sqrt(1 - a))) * 0.000621371; // miles
}

// Robust paginated fetch (throws on ArcGIS errors)
function fetchAll(url, baseParams, pageSize) {
  baseParams = baseParams || {};
  pageSize = pageSize || PAGE_SIZE;

  var offset = 0;
  var out = [];
  var page = 0;

  while (true) {
    var params = {};
    var k;
    for (k in baseParams) if (baseParams.hasOwnProperty(k)) params[k] = baseParams[k];
    params.resultOffset = offset;
    params.resultRecordCount = pageSize;
    params.orderByFields = 'OBJECTID';

    var resp = UrlFetchApp.fetch(url + '?' + toQS(params), { muteHttpExceptions: true });
    var text = resp.getContentText();
    var j;
    try {
      j = JSON.parse(text);
    } catch (e) {
      throw new Error('ArcGIS JSON parse failed: ' + e + ' :: ' + text.slice(0, 200));
    }
    if (j.error) {
      var details = j.error && j.error.details ? j.error.details.join('; ') : '';
      throw new Error('ArcGIS query error: ' + j.error.message + (details ? ' :: ' + details : ''));
    }
    var feats = j.features || [];
    // push feats
    for (var i = 0; i < feats.length; i++) out.push(feats[i]);

    if (page % BUILD_LOG_EVERY === 0) {
      Logger.log('Fetched page ' + page + ' (' + feats.length + ' rows)');
    }
    if (feats.length < pageSize) break;
    offset += pageSize;
    page++;
    Utilities.sleep(API_CALL_DELAY_MS);
  }
  return out;
}

// ========== Builder (run manually; allowed to use DriveApp) ==========
function FRA_FETCH_AND_CACHE(force) {
  force = !!force;

  if (!force) {
    var files = DriveApp.getFilesByName(FRA_CACHE_FILE);
    if (files.hasNext()) {
      var f = files.next();
      Logger.log('Cache present (fileId=' + f.getId() + ', size=' + f.getSize() + ' bytes). Pass true to force rebuild.');
      return;
    }
  }

  Logger.log('Fetching FRA nodes...');
  var nodeParams = {
    f: 'json',
    where: '1=1', // safest; filter later if desired
    outFields: 'FRANODEID', // coords come from geometry, not attributes
    returnGeometry: true,
    outSR: 4326
  };
  var nodeFeats = fetchAll(FRA_NODES_URL, nodeParams, PAGE_SIZE);

  var nodes = {}; // id -> {lat, lon, edges: []}
  for (var i = 0; i < nodeFeats.length; i++) {
    var f = nodeFeats[i];
    var id = f && f.attributes && f.attributes.FRANODEID;
    var geom = f && f.geometry;
    if (id == null || !geom || typeof geom.y !== 'number' || typeof geom.x !== 'number') continue;
    nodes[id] = { lat: geom.y, lon: geom.x, edges: [] };
  }
  Logger.log('Loaded ' + Object.keys(nodes).length + ' nodes.');

  Logger.log('Fetching FRA lines...');
  var lineParams = {
    f: 'json',
    where: '1=1',
    outFields: 'FRFRANODE,TOFRANODE,MILES',
    returnGeometry: false
  };
  var lineFeats = fetchAll(FRA_LINES_URL, lineParams, PAGE_SIZE);

  // Deduplicate parallel edges: keep the shortest per unordered pair
  function edgeKey(a, b) { return (String(a) < String(b)) ? (a + '|' + b) : (b + '|' + a); }
  var shortest = {}; // key -> miles

  for (i = 0; i < lineFeats.length; i++) {
    f = lineFeats[i];
    var a = f && f.attributes && f.attributes.FRFRANODE;
    var b = f && f.attributes && f.attributes.TOFRANODE;
    var m = Number(f && f.attributes && f.attributes.MILES);
    if (!nodes[a] || !nodes[b] || !isFinite(m)) continue;
    var k = edgeKey(a, b);
    if (shortest[k] == null || m < shortest[k]) shortest[k] = m;
  }

  // Build undirected adjacency
  for (var kKey in shortest) {
    if (!shortest.hasOwnProperty(kKey)) continue;
    var parts = kKey.split('|');
    var aa = parts[0], bb = parts[1];
    nodes[aa].edges.push({ to: bb, w: shortest[kKey] });
    nodes[bb].edges.push({ to: aa, w: shortest[kKey] });
  }

  // Replace existing cache file(s)
  var existing = DriveApp.getFilesByName(FRA_CACHE_FILE);
  while (existing.hasNext()) existing.next().setTrashed(true);
  var file = DriveApp.createFile(FRA_CACHE_FILE, JSON.stringify(nodes));
  Logger.log('Cached network with ' + Object.keys(nodes).length + ' nodes and ' + Object.keys(shortest).length + ' undirected edges. fileId=' + file.getId());
  Logger.log('IMPORTANT: Share this file as "Anyone with the link" and paste its ID into FRA_CACHE_PUBLIC_FILE_ID.');
}

// Helper (manual): list cache files so you can copy an ID easily
function FRA_LIST_CACHE_FILES() {
  var it = DriveApp.getFilesByName(FRA_CACHE_FILE);
  if (!it.hasNext()) { Logger.log('No fra_network.json found. Run FRA_FETCH_AND_CACHE() first.'); return; }
  while (it.hasNext()) {
    var f = it.next();
    Logger.log('Found: name=' + f.getName() + ' id=' + f.getId() + ' size=' + f.getSize());
  }
}

// ========== Runtime (no DriveApp below this line) ==========
var __NET_CACHE = { obj: null, ts: 0 };
var NETWORK_TTL_MS = 10 * 60 * 1000; // reuse parsed network for 10 minutes

function loadCachedNetwork() {
  var now = Date.now();
  if (__NET_CACHE.obj && (now - __NET_CACHE.ts) < NETWORK_TTL_MS) return __NET_CACHE.obj;

  var url = _publicFileUrl();
  var resp = UrlFetchApp.fetch(url, { muteHttpExceptions: true });
  var text = resp.getContentText();
  var obj;
  try { obj = JSON.parse(text); } catch (e) {
    throw new Error('Failed to parse fra_network.json (is the file public?): ' + e);
  }
  __NET_CACHE = { obj: obj, ts: now };
  return obj;
}

function nearestNode(lat, lon, network) {
  var best = null, bd = Infinity;
  var id;
  for (id in network) {
    if (!network.hasOwnProperty(id)) continue;
    var n = network[id];
    var d = hav(lat, lon, n.lat, n.lon);
    if (d < bd) { bd = d; best = id; }
  }
  return best;
}

// Fast rectangular corridor around src–dst (robust & simple)
function buildSubgraphBBox(network, src, dst, bufferMiles) {
  var a = network[src], b = network[dst];
  var latMin = Math.min(a.lat, b.lat), latMax = Math.max(a.lat, b.lat);
  var lonMin = Math.min(a.lon, b.lon), lonMax = Math.max(a.lon, b.lon);

  var midLat = (latMin + latMax) / 2;
  var dLat = bufferMiles / 69.0;
  var cosML = Math.cos(midLat * Math.PI / 180);
  if (cosML < 0.2) cosML = 0.2; // guard near poles
  var dLon = bufferMiles / (69.0 * cosML);

  var minLat = latMin - dLat, maxLat = latMax + dLat;
  var minLon = lonMin - dLon, maxLon = lonMax + dLon;

  var keep = {};
  for (var id in network) {
    if (!network.hasOwnProperty(id)) continue;
    var n = network[id];
    if (n.lat >= minLat && n.lat <= maxLat && n.lon >= minLon && n.lon <= maxLon) keep[id] = true;
  }

  var sub = {};
  for (id in keep) if (keep.hasOwnProperty(id)) sub[id] = { lat: network[id].lat, lon: network[id].lon, edges: [] };
  for (id in keep) {
    if (!keep.hasOwnProperty(id)) continue;
    var edges = network[id].edges;
    for (var i = 0; i < edges.length; i++) {
      var e = edges[i];
      if (keep[e.to]) sub[id].edges.push(e);
    }
  }
  return sub;
}

// --------- Min-heap priority queue (ES5) ---------
function MinHeap() { this.h = []; }
MinHeap.prototype.size = function () { return this.h.length; };
MinHeap.prototype.push = function (item) {
  this.h.push(item); this._up(this.h.length - 1);
};
MinHeap.prototype.pop = function () {
  if (!this.h.length) return null;
  var top = this.h[0];
  var end = this.h.pop();
  if (this.h.length) { this.h[0] = end; this._down(0); }
  return top;
};
MinHeap.prototype._up = function (i) {
  var h = this.h;
  while (i > 0) {
    var p = (i - 1) >> 1;
    if (h[i].prio >= h[p].prio) break;
    var tmp = h[i]; h[i] = h[p]; h[p] = tmp;
    i = p;
  }
};
MinHeap.prototype._down = function (i) {
  var h = this.h;
  while (true) {
    var l = 2 * i + 1, r = l + 1, s = i;
    if (l < h.length && h[l].prio < h[s].prio) s = l;
    if (r < h.length && h[r].prio < h[s].prio) s = r;
    if (s === i) break;
    var tmp = h[i]; h[i] = h[s]; h[s] = tmp;
    i = s;
  }
};

// --------- A* with hard limits ---------
function astar(network, src, dst) {
  if (!network || typeof network !== 'object') throw new Error('astar(): network not loaded');
  var startTime = Date.now();

  var g = {};
  var ids = Object.keys(network);
  for (var i = 0; i < ids.length; i++) g[ids[i]] = Infinity;
  g[src] = 0;

  var pq = new MinHeap();
  pq.push({ id: src, prio: hav(network[src].lat, network[src].lon, network[dst].lat, network[dst].lon) });

  var closed = {};
  var expansions = 0;

  while (pq.size()) {
    if ((Date.now() - startTime) > SEARCH_HARD_LIMIT_MS) return { ok: false, reason: 'time' };
    if (expansions > SEARCH_MAX_EXPANSIONS) return { ok: false, reason: 'expansions' };

    var cur = pq.pop();
    if (!cur) break;
    var u = cur.id;
    if (closed[u]) continue;

    if (u === dst) return { ok: true, miles: g[dst] };

    closed[u] = true;
    expansions++;

    var uNode = network[u];
    var edges = uNode.edges;
    for (var j = 0; j < edges.length; j++) {
      var e = edges[j];
      var v = e.to;
      if (closed[v]) continue;
      var tentative = g[u] + e.w;
      if (tentative < g[v]) {
        g[v] = tentative;
        var hv = hav(network[v].lat, network[v].lon, network[dst].lat, network[dst].lon);
        pq.push({ id: v, prio: tentative + hv });
      }
    }
  }
  return { ok: false, reason: 'unreachable' };
}

// ========== Public entry (custom function safe) ==========
/**
* Shortest rail distance (miles) via FRA network between two coordinates.
* Returns conservative fallback if exact path can't be found within limits.
*
* @param {number} startLat
* @param {number} startLng
* @param {number} endLat
* @param {number} endLng
* @return {number|string}
* @customfunction
*/
function FRA_RAIL_MILES(startLat, startLng, endLat, endLng) {
  try {
    var network = loadCachedNetwork();

    var src = nearestNode(startLat, startLng, network);
    var dst = nearestNode(endLat, endLng, network);
    if (!src || !dst) return 'No nearby FRA node found for start or end point';

    for (var bi = 0; bi < CORRIDOR_BUFFERS.length; bi++) {
      var buf = CORRIDOR_BUFFERS[bi];
      var sub = buildSubgraphBBox(network, src, dst, buf);
      if (!sub[src] || !sub[dst]) continue;
      var res = astar(sub, src, dst);
      if (res.ok) return res.miles;
      if (res.reason === 'time' || res.reason === 'expansions') continue; // widen and retry
    }

    var resFull = astar(network, src, dst);
    if (resFull.ok) return resFull.miles;

    var straight = hav(network[src].lat, network[src].lon, network[dst].lat, network[dst].lon);
    return Number((straight * FALLBACK_DETOUR_FACTOR).toFixed(2));
  } catch (e) {
    return 'Error: ' + (e && e.message ? e.message : String(e));
  }
}

/**** MATERIALS AGGREGATION (Element-ID only, 2% dim clustering)
* - A5: per-floor grouping by Element Identifier, cluster dimensions within ±2%
* - A4: all-floors grouping by Element Identifier, same clustering
* - Dimensions are ONLY set if parsed from Family/Type or derived from Area & Volume.
* - Sorted by Material → Element Identifier → dims.
*****************************************************************/

/* ========= PUBLIC: A5 (per-floor) ========= */
function MATERIALS_AGG_JSON_A5(sheetName, mappingJSON) {
var rows = _MAT__readRows(sheetName, mappingJSON);
var grouped = _MAT__groupByElemId(rows, /*byFloor=*/true, /*tolPct=*/0.02);
var arr = _MAT__groupsToArray(grouped);
arr.sort(_MAT__cmpByMaterialElemDims);
return JSON.stringify(arr);
}
function MATERIALS_AGG_TABLE_A5(sheetName, mappingJSON) {
var arr = JSON.parse(MATERIALS_AGG_JSON_A5(sheetName, mappingJSON));
return _MAT__toTable(arr, /*includeFloor=*/true);
}

/* ========= PUBLIC: A4 (all floors) ========= */
function MATERIALS_AGG_JSON_A4(sheetName, mappingJSON) {
var rows = _MAT__readRows(sheetName, mappingJSON);
var grouped = _MAT__groupByElemId(rows, /*byFloor=*/false, /*tolPct=*/0.02);
var arr = _MAT__groupsToArray(grouped);
arr.sort(_MAT__cmpByMaterialElemDims);
return JSON.stringify(arr);
}
function MATERIALS_AGG_TABLE_A4(sheetName, mappingJSON) {
var arr = JSON.parse(MATERIALS_AGG_JSON_A4(sheetName, mappingJSON));
return _MAT__toTable(arr, /*includeFloor=*/false);
}

/* ======== CORE READ + NORMALIZE (no fake dims) ======== */
function _MAT__readRows(sheetName, mappingJSON){
var ss = SpreadsheetApp.getActive();
var sh = (sheetName && String(sheetName).trim()!=='') ? ss.getSheetByName(String(sheetName).trim())
: ss.getActiveSheet();
if (!sh) throw new Error('Sheet "'+(sheetName||'(active)')+'" not found.');
var vals = sh.getDataRange().getValues();
if (vals.length < 2) return [];

var head = vals[0].map(function (h) { return String(h||'').trim(); });
var map = _MATv4_buildMap(head, mappingJSON);

var out = [];
for (var r=1;r<vals.length;r++){
var row = vals[r];
if (_blank(row)) continue;

var floor = _get(row, head, map.floor) || 'Unspecified';
var elId = _get(row, head, map.element_id) || '';
var famType = _get(row, head, map.family_type) || '';
var famName = _get(row, head, map.family_name) || '';
var baseMat = _get(row, head, map.base_material) || '';
var matLbl = _get(row, head, map.material) || baseMat || famType || elId || 'Material';
var countRaw = _num(_get(row, head, map.count));
var count = (countRaw == null || countRaw <= 0) ? 1 : countRaw;

var area_m2_row = _num(_get(row, head, map.area_m2));
var volume_m3_row = _num(_get(row, head, map.volume_m3));
var area_each_m2 = (area_m2_row!=null && count>0) ? (area_m2_row / count) : null;
var volume_each_m3 = (volume_m3_row!=null && count>0) ? (volume_m3_row / count) : null;

var density_kg_m3 = _num(_get(row, head, map.density_kg_m3));
var mass_lb_each = _toPounds(_get(row, head, map.mass_lb), 'lb');
if (!(mass_lb_each>0)) mass_lb_each = _toPounds(_get(row, head, map.mass_kg), 'kg');
if (!(mass_lb_each>0) && (density_kg_m3>0) && (volume_each_m3>0)) {
mass_lb_each = (density_kg_m3 * volume_each_m3) * 2.2046226218;
}
if (!(mass_lb_each>0)) continue; // cannot aggregate without mass

// Try to parse dims from Type/Family text
var dimFromText = _MAT__parseDimsFromText(famType + ' ' + famName);
// If we have area & volume, we can derive thickness = V/A
var thickness_ft = null;
if (volume_each_m3>0 && area_each_m2>0) thickness_ft = (volume_each_m3/area_each_m2) * 3.28084;

// Build confident dims (no fake defaults):
var L_ft=null, W_ft=null, H_ft=null;
if (dimFromText && dimFromText.length>=3) {
// Use the three tokens we parsed (order-agnostic later)
var d = dimFromText.slice(0,3).map(Number);
// pick a stable ordering for display (largest→smallest)
d.sort(function(a,b){return b-a;});
L_ft=d[0]; W_ft=d[1]; H_ft=d[2];
} else if (thickness_ft>0) {
// We only know a thickness—surface plan dims unknown; keep L/W null
H_ft = thickness_ft;
}
// No else: if we can't infer, keep all null (no fake values)

out.push({
floor:String(floor),
element_id:String(elId),
family_type:String(famType),
family_name:String(famName),
base_material:String(baseMat),
material:String(matLbl),
L_ft:L_ft, W_ft:W_ft, H_ft:H_ft, // may be nulls
area_m2_each: area_each_m2||null,
volume_m3_each: volume_each_m3||null,
density_kg_m3: density_kg_m3||null,
mass_lb_each: mass_lb_each,
count: count
});
}
return out;
}

/* ======== GROUPING: by Element Identifier with 2% dim clustering ======== */
function _MAT__groupByElemId(rows, byFloor, tolPct){
var buckets = {}; // key: (floor|ALL) + '|' + element_id -> array of clusters
var keyFor = function(floor, el){ return (byFloor?String(floor):'ALL')+'|'+String(el); };

rows.forEach(function(it){
var k = keyFor(it.floor, it.element_id);
if (!buckets[k]) buckets[k] = [];
var cluster = _MAT__findCluster(buckets[k], it, tolPct);
if (!cluster) {
cluster = _MAT__makeCluster(it);
buckets[k].push(cluster);
} else {
_MAT__absorb(cluster, it);
}
});
return buckets;
}

function _MAT__findCluster(list, it, tolPct){
for (var i=0;i<list.length;i++){
if (_MAT__dimsClose(list[i], it, tolPct)) return list[i];
}
return null;
}

/* Compare dims ignoring order. Only compare values known in BOTH.
* Pass if every comparable pair differs by <= tolPct (relative).
*/
function _MAT__dimsClose(a, b, tolPct){
var da = _MAT__dimList(a), db = _MAT__dimList(b);
if (!da.length && !db.length) return true; // both unknown → treat as same
if (!da.length || !db.length) return false;
// compare sorted lists up to min length
da.sort(function(x,y){return x-y;}); db.sort(function(x,y){return x-y;});
var n = Math.min(da.length, db.length);
for (var i=0;i<n;i++){
var x = da[i], y = db[i];
var rel = Math.abs(x - y) / Math.max(x,y);
if (rel > tolPct) return false;
}
return true;
}
function _MAT__dimList(x){
var arr = [];
if (Number(x.L_ft)>0) arr.push(Number(x.L_ft));
if (Number(x.W_ft)>0) arr.push(Number(x.W_ft));
if (Number(x.H_ft)>0) arr.push(Number(x.H_ft));
return arr;
}

function _MAT__makeCluster(it){
return {
floor: it.floor,
element_id: it.element_id,
family_type: it.family_type,
base_material: it.base_material,
material: it.material,
// representative dims (we'll running-average known ones)
L_ft: it.L_ft||null,
W_ft: it.W_ft||null,
H_ft: it.H_ft||null,
// rollups
area_m2_each: it.area_m2_each||null, // keep first seen (piece-level)
volume_m3_each: it.volume_m3_each||null, // keep first seen
density_kg_m3: it.density_kg_m3||null,
mass_lb_each: it.mass_lb_each, // keep first seen (per-piece)
count: 0,
total_mass_lb: 0
};
}
function _MAT__absorb(c, it){
// average dims when both known; keep known if target unknown
function avgDim(prop){
var a = Number(c[prop]), b = Number(it[prop]);
if (a>0 && b>0) c[prop] = (a + b)/2;
else if (!(a>0) && (b>0)) c[prop] = b;
}
avgDim('L_ft'); avgDim('W_ft'); avgDim('H_ft');

c.count += Number(it.count)||0;
c.total_mass_lb += (Number(it.count)||0) * Number(it.mass_lb_each||0);

// material/base/family should be stable per element_id; if not, keep earliest
}

/* Convert buckets to flat array; for A4 we output floor='ALL' */
function _MAT__groupsToArray(buckets){
var arr=[];
Object.keys(buckets).forEach(function(k){
var list = buckets[k];
for (var i=0;i<list.length;i++){
var g = list[i];
arr.push({
floor: k.split('|')[0],
element_id: g.element_id,
family_type: g.family_type,
base_material: g.base_material,
material: g.material,
L_ft: g.L_ft||null, W_ft: g.W_ft||null, H_ft: g.H_ft||null,
density_kg_m3: g.density_kg_m3||null,
area_m2_each: g.area_m2_each||null,
volume_m3_each: g.volume_m3_each||null,
mass_lb_each: g.total_mass_lb>0 && g.count>0 ? (g.total_mass_lb / g.count) : g.mass_lb_each,
count: g.count,
total_mass_lb: g.total_mass_lb
});
}
});
return arr;
}

/* =========== Parsing & mapping helpers =========== */

/* Try to find 3D patterns in text like:
* - 96" x 48" x 6" (inches)
* - 8' 0" x 4' 0" x 6" (mixed ft/in)
* - 2400x1200x150 mm
* - 2.4 x 1.2 x 0.15 m
* Also catch HSS/PL/etc but only use thickness if we can get 3 tokens—otherwise leave dims null.
*/
function _MAT__parseDimsFromText(text){
if (!text) return null;
var s = String(text);

// Split by "x" or "×" into up to 3 tokens; parse each token into feet if it has units
var parts = s.split(/x|×/i);
if (parts.length>=3){
var d=[];
for (var i=0;i<3;i++){
var ft = _MAT__parseDimTokenToFeet(parts[i]);
if (!(ft>0)) return null; // need confidence in all three
d.push(ft);
}
return d;
}

// Try trailing-unit triple: "96 48 6 in" or "2400 1200 150 mm"
var m = s.match(/(\d+(?:\.\d+)?)(?:\s*[x×]\s*|\s+)(\d+(?:\.\d+)?)(?:\s*[x×]\s*|\s+)(\d+(?:\.\d+)?)\s*(mm|cm|m|in|")\b/i);
if (m){
var unit = m[4].toLowerCase();
function toFt(v){
var n = Number(v);
if (unit==='mm') return n/304.8;
if (unit==='cm') return n/30.48;
if (unit==='m') return n*3.28084;
// in or "
return n/12;
}
return [toFt(m[1]), toFt(m[2]), toFt(m[3])];
}

// Thickness cues like: "6 in slab", "thk 6\"", "Thickness 150 mm"
var t = _MAT__parseThicknessToFeet(s);
if (t>0){ return [null,null,t]; }

return null;
}

function _MAT__parseDimTokenToFeet(tok){
var x = String(tok||'').trim();
if (!x) return null;

// feet-inches like 8' 6" or 8'-6"
var m = x.match(/^\s*(\d+(?:\.\d+)?)\s*'\s*(\d+(?:\.\d+)?)(?:\s*")?\s*$/);
if (m) return Number(m[1]) + Number(m[2])/12;

// pure feet like 8 ft
m = x.match(/^\s*(\d+(?:\.\d+)?)\s*(?:ft|feet)\s*$/i);
if (m) return Number(m[1]);

// inches w/ optional fraction: 6 3/8", 6.25"
m = x.match(/^\s*(\d+(?:\.\d+)?)(?:\s+(\d+)\/(\d+))?\s*(?:in|")\s*$/i);
if (m){
var v = Number(m[1]);
if (m[2] && m[3]) v += Number(m[2])/Number(m[3]);
return v/12;
}

// mm/cm/m with unit
m = x.match(/^\s*(\d+(?:\.\d+)?)\s*(mm|cm|m)\s*$/i);
if (m){
var n=Number(m[1]), u=m[2].toLowerCase();
if (u==='mm') return n/304.8;
if (u==='cm') return n/30.48;
if (u==='m') return n*3.28084;
}

// bare number → assume inches only if token had explicit " marks elsewhere (avoid false)
return null;
}

function _MAT__parseThicknessToFeet(s){
var m = s.match(/thk(?:ness)?\.?\s*(\d+(?:\.\d+)?)(?:\s+(\d+)\/(\d+))?\s*(?:in|")/i);
if (m){
var v = Number(m[1]); if (m[2]&&m[3]) v += Number(m[2])/Number(m[3]);
return v/12;
}
m = s.match(/(\d+(?:\.\d+)?)\s*(?:in|")\s*(?:slab|thk|thickness)/i);
if (m){ return Number(m[1])/12; }
m = s.match(/(\d+(?:\.\d+)?)\s*(mm|cm|m)\s*(?:slab|thk|thickness)/i);
if (m){
var n=Number(m[1]), u=m[2].toLowerCase();
if (u==='mm') return n/304.8;
if (u==='cm') return n/30.48;
if (u==='m') return n*3.28084;
}
return null;
}

/* ======== header mapping (v4) ======== */
function _MATv4_buildMap(head, mappingJSON) {
  var map = {}, user = {};
  if (mappingJSON) { try { user = (typeof mappingJSON==='string') ? JSON.parse(mappingJSON) : mappingJSON; } catch(e){} }
  function add(k, names) {
    if (user[k]) { map[k] = user[k]; return; }
    for (var i=0;i<(names||[]).length;i++){
      var idx = _hdr(head, names[i]);
      if (idx>-1) { map[k] = head[idx]; return; }
    }
    map[k] = null;
  }
  add('floor',         ['Level: Name','Level Name','Level','Floor','Storey Name','Storey','Story']);
  add('element_id',    ['Element Identifier','Element ID','Mark','Type Mark']);
  add('family_type',   ['Family and Type','Family and Type Name','Type Name']);
  add('family_name',   ['Family Name','Family']);
  add('base_material', ['Base Material','BaseMaterial']);
  add('material',      ['material','Material','Category','Section','Material Type']);
  // IMPORTANT: carry as-is (do NOT auto-map to Gross Floor Area)
  add('area_m2',       ['Area','Area (m2)','Element Area (m2)']);
  add('volume_m3',     ['Volume','Volume (m3)','Element Volume (m3)']);
  add('density_kg_m3', ['Density','Density (kg/m3)','Density (kg/m^3)']);
  add('count',         ['Count','#','Quantity','Qty']);
  return map;
}
// === add these tiny helpers (if not present) ===
function _inchFracToInches(x){ // "5/16" or "12.5" → inches (Number)
  var s = String(x).trim();
  if (s.indexOf('/')>-1){
    var p=s.split('/'); if (p.length===2) return Number(p[0])/Number(p[1]);
  }
  return Number(s);
}
function _inToFt(n){ return Number(n)/12; }
// === replace this parser with the upgraded one ===
function _MATv4_parseDims(material, baseMat, famName, typeName){
  var matStr = (String(material||'')+' '+String(baseMat||'')).toLowerCase();
  var famStr = String(famName||'');
  var typeStr= String(typeName||'');
  var isConcrete = /concrete|conc\b/i.test(matStr) || /concrete|conc\b/i.test(typeStr) || /concrete|conc\b/i.test(famStr);
  var isSteel    = /steel/i.test(matStr) || /\b(HSS|W|WF|WT|S|C|MC|L|PL|PIPE)\b/i.test(typeStr);
  var len_ft=null, width_ft=null, depth_ft=null, thickness_in=null;
  // ---------------- Concrete ----------------
  if (isConcrete){
    if (/column/i.test(famStr)){
      // columns: "length" x "width" (both in inches)
      var m = typeStr.match(/(\d+(?:\.\d+)?|\d+\/\d+)\s*(?:in|")\s*[x×]\s*(\d+(?:\.\d+)?|\d+\/\d+)\s*(?:in|")/i);
      if (m){
        len_ft   = _inToFt(_inchFracToInches(m[1]));
        width_ft = _inToFt(_inchFracToInches(m[2]));
      }
    } else if (/beam/i.test(famStr)){
      // beams: "width" x "depth" (inches)
      var mb = typeStr.match(/(\d+(?:\.\d+)?|\d+\/\d+)\s*(?:in|")\s*[x×]\s*(\d+(?:\.\d+)?|\d+\/\d+)\s*(?:in|")/i);
      if (mb){
        width_ft = _inToFt(_inchFracToInches(mb[1]));
        depth_ft = _inToFt(_inchFracToInches(mb[2]));
      }
    } else {
      // slabs/walls: e.g. ‘7" concrete’, ‘12" concrete slab’, or thk patterns
      var ms = typeStr.match(/(\d+(?:\.\d+)?|\d+\/\d+)\s*(?:in|")\s*(?:concrete(?:\s*slab)?|conc(?:\s*slab)?)/i);
      if (ms){
        depth_ft = _inToFt(_inchFracToInches(ms[1]));
      } else {
        var mt = typeStr.match(/thk(?:ness)?\.?\s*(\d+(?:\.\d+)?|\d+\/\d+)\s*(?:in|")/i);
        if (mt) depth_ft = _inToFt(_inchFracToInches(mt[1]));
      }
    }
    return {len_ft, width_ft, depth_ft, thickness_in};
  }
  // ---------------- Steel ----------------
  if (isSteel){
    var t = typeStr;
    // HSS rectangular (allow fractions & decimals): HSS 6x8x3/8
    var hssRect = t.match(/\bHSS\s*(\d+(?:\.\d+)?|\d+\/\d+)\s*[x×]\s*(\d+(?:\.\d+)?|\d+\/\d+)\s*(?:[x×]\s*(\d+(?:\.\d+)?|\d+\/\d+))?/i);
    if (hssRect){
      var a = _inchFracToInches(hssRect[1]), b = _inchFracToInches(hssRect[2]);
      width_ft = _inToFt(a);
      depth_ft = _inToFt(b);
      if (hssRect[3]!=null) thickness_in = _inchFracToInches(hssRect[3]);
      return {len_ft, width_ft, depth_ft, thickness_in};
    }
    // HSS round (OD x t): HSS 10.75 x 0.365
    var hssRound = t.match(/\bHSS\s*(\d+(?:\.\d+))\s*[x×]\s*(\d+(?:\.\d+|(?:\d+\/\d+)))\b/i);
    if (hssRound){
      var od_in = Number(hssRound[1]);
      width_ft = _inToFt(od_in);
      depth_ft = _inToFt(od_in);
      thickness_in = _inchFracToInches(hssRound[2]);
      return {len_ft, width_ft, depth_ft, thickness_in};
    }
    // W / WF shapes: W12x50, WF 14x233
    var w = t.match(/\bW(?:F)?\s*(\d+(?:\.\d+)?)\s*[x×]\s*\d+(?:\.\d+)?/i);
    if (w){
      depth_ft = _inToFt(Number(w[1]));
      return {len_ft, width_ft, depth_ft, thickness_in};
    }
    // S-shapes: S12x50
    var s = t.match(/\bS\s*(\d+(?:\.\d+)?)\s*[x×]\s*\d+(?:\.\d+)?/i);
    if (s){
      depth_ft = _inToFt(Number(s[1]));
      return {len_ft, width_ft, depth_ft, thickness_in};
    }
    // Channels: C10x20 or MC12x31.8
    var c = t.match(/\bM?C\s*(\d+(?:\.\d+)?)\s*[x×]\s*\d+(?:\.\d+)?/i);
    if (c){
      depth_ft = _inToFt(Number(c[1]));
      return {len_ft, width_ft, depth_ft, thickness_in};
    }
    // Tees: WT12x38
    var wt = t.match(/\bWT\s*(\d+(?:\.\d+)?)\s*[x×]\s*\d+(?:\.\d+)?/i);
    if (wt){
      depth_ft = _inToFt(Number(wt[1]));
      return {len_ft, width_ft, depth_ft, thickness_in};
    }
    // Angles: L4x4x3/8 (or L 6 x 4 x 1/2)
    var L = t.match(/\bL\s*(\d+(?:\.\d+)?|\d+\/\d+)\s*[x×]\s*(\d+(?:\.\d+)?|\d+\/\d+)(?:\s*[x×]\s*(\d+(?:\.\d+)?|\d+\/\d+))?/i);
    if (L){
      width_ft = _inToFt(_inchFracToInches(L[1]));
      depth_ft = _inToFt(_inchFracToInches(L[2]));
      if (L[3]!=null) thickness_in = _inchFracToInches(L[3]);
      return {len_ft, width_ft, depth_ft, thickness_in};
    }
    // Plates: PL 1/2 x 12 x 24 (thk × width × length), allow 2-part too
    var pl = t.match(/\bPL(?:ATE)?\s*(\d+(?:\.\d+)?|\d+\/\d+)\s*[x×]\s*(\d+(?:\.\d+)?|\d+\/\d+)(?:\s*[x×]\s*(\d+(?:\.\d+)?|\d+\/\d+))?/i);
    if (pl){
      thickness_in = _inchFracToInches(pl[1]);
      width_ft = _inToFt(_inchFracToInches(pl[2]));
      if (pl[3]!=null) len_ft = _inToFt(_inchFracToInches(pl[3]));
      // treat thickness as "depth" if nothing else set (optional; keeps a 3D sense)
      if (depth_ft==null) depth_ft = _inToFt(thickness_in);
      return {len_ft, width_ft, depth_ft, thickness_in};
    }
    // Pipe: PIPE 8", PIPE 6 in, or 12.75" OD
    var pipe = t.match(/\bPIPE\s*(\d+(?:\.\d+)?)(?:\s*(?:in|"))?/i) || t.match(/(\d+(?:\.\d+)?)\s*(?:in|")\s*OD\b/i);
    if (pipe){
      var dia = Number(pipe[1]);
      width_ft = _inToFt(dia);
      depth_ft = _inToFt(dia);
      return {len_ft, width_ft, depth_ft, thickness_in};
    }
  }
  // Fallback: nothing parsed
  return {len_ft, width_ft, depth_ft, thickness_in};
}

/* ======== table/ordering helpers ======== */
function _MAT__toTable(arr, includeFloor){
var head = includeFloor
? ['Floor','Element Identifier','Family and Type','Base Material','Material','L_ft','W_ft','H_ft','Density_kg_m3','Count','Mass_each_lb','Total_mass_lb','Area_each_m2','Volume_each_m3']
: ['Element Identifier','Family and Type','Base Material','Material','L_ft','W_ft','H_ft','Density_kg_m3','Count','Mass_each_lb','Total_mass_lb','Area_each_m2','Volume_each_m3'];

var rows = [head];
arr.forEach(function(g){
var core = [
g.element_id, g.family_type, g.base_material, g.material,
_r3(g.L_ft), _r3(g.W_ft), _r3(g.H_ft), _r3(g.density_kg_m3),
g.count, _r1(g.mass_lb_each), _r1(g.total_mass_lb), _r3(g.area_m2_each), _r3(g.volume_m3_each)
];
rows.push(includeFloor ? [g.floor].concat(core) : core);
});
return rows;
}

function _MAT__cmpByMaterialElemDims(a,b){
function s(x){ return String(x||'').toLowerCase(); }
if (s(a.material)!==s(b.material)) return s(a.material)<s(b.material)?-1:1;
if (s(a.element_id)!==s(b.element_id)) return s(a.element_id)<s(b.element_id)?-1:1;
// tie-break by known dims (nulls last)
var ad=_MAT__dimList(a).sort(function(x,y){return x-y;}), bd=_MAT__dimList(b).sort(function(x,y){return x-y;});
var n=Math.min(ad.length, bd.length);
for (var i=0;i<n;i++){ if (ad[i]!==bd[i]) return ad[i]<bd[i]?-1:1; }
if (ad.length!==bd.length) return bd.length-ad.length; // prefer having dims first
return 0;
}

/* ======== small shared utils ======== */
function _hdr(head, name) {
var target = String(name).toLowerCase();
for (var i=0;i<head.length;i++){
if (String(head[i]).trim().toLowerCase() === target) return i;
}
var normT = target.replace(/[^a-z0-9]/g,'');
for (var j=0;j<head.length;j++){
var normH = String(head[j]).trim().toLowerCase().replace(/[^a-z0-9]/g,'');
if (normH === normT) return j;
}
return -1;
}
function _get(row, head, headerName) {
if (!headerName) return null;
for (var i=0;i<head.length;i++){
if (head[i] === headerName) return row[i];
}
return null;
}
function _blank(row) {
for (var i=0;i<row.length;i++){
if (row[i] !== '' && row[i] != null) return false;
}
return true;
}
function _num(x) {
var n = Number(x);
return isFinite(n) ? n : null;
}
function _toPounds(v, unit) {
if (v==null || v==='') return null;
var n = Number(v); if (!isFinite(n)) return null;
unit = String(unit||'lb').toLowerCase();
if (unit==='lb' || unit==='lbs' || unit==='pound' || unit==='pounds') return n;
if (unit==='kg' || unit==='kilogram' || unit==='kilograms') return n*2.2046226218;
return n;
}
function _r1(x){ return Math.round(Number(x||0)*10)/10; }
function _r3(x){ var v = Number(x); return isFinite(v) ? Math.round(v*1000)/1000 : null; }

/***** TRIP ESTIMATION =====================================================
 * Input: aggregated JSON from MATERIALS_AGG_JSON()
 * Output: spill table per Floor × Material with trip counts per mode.
 *
 * Rules:
 *  - Oversize threshold: if any per-piece dimension > (1+tol)*maxDim
 *    OR per-piece mass > maxWeight for a given mode → that piece is
 *    an oversize *for that mode only* and requires its own trip for that leg.
 *  - Otherwise pieces can be mixed across different dimensions of the same
 *    material (same supplier assumption) as long as each piece fits the mode.
 *  - Packing heuristic defaults to weight-only for truck/rail/container;
 *    optionally enable "length_packing": "greedy" to enforce deck/container
 *    length capacity alongside weight.
 *
 * Options JSON (all optional):
 * {
 *   "oversize_tol": 0.05,
 *   "truck": {"maxLen_ft":53,"maxWidth_ft":8.5,"maxHeight_ft":8.5,"maxWeight_lb":48000, "length_packing": false},
 *   "rail":  {"maxLen_ft":62,"maxWidth_ft":10.5,"maxHeight_ft":11.6667,"maxWeight_lb":182000, "length_packing": false},
 *   "feu":   {"maxLen_ft":40,"maxWidth_ft":8,"maxHeight_ft":8.5,"maxWeight_lb":48000, "length_packing": false},
 *   "teu":   {"maxLen_ft":20,"maxWidth_ft":8,"maxHeight_ft":8.5,"maxWeight_lb":48000, "length_packing": false},
 *   "container_strategy": "best_of"   // "feu_only" | "teu_only" | "best_of"
 * }
 *************************************************************************/

function TRIP_COUNTS_TABLE(aggJSON, optionsJSON) {
  var items = (typeof aggJSON === 'string') ? JSON.parse(aggJSON||'[]') : (aggJSON||[]);
  var opt = _TRIP__opts(optionsJSON);

  // group by floor|material|supplier
  var group = {};
  items.forEach(function (g) {
    var key = g.floor + '|' + g.material + '|' + (g.supplier||g.material);
    if (!group[key]) group[key] = { floor:g.floor, material:g.material, supplier:(g.supplier||g.material), pieces:[] };
    group[key].pieces.push({
      L_ft: Number(g.L_ft), W_ft: Number(g.W_ft), H_ft: Number(g.H_ft),
      mass_lb: Number(g.mass_lb_each), count: Number(g.count)
    });
  });

  var head = [
    'Floor','Material','Supplier',
    'Truck_trips','Truck_oversize',
    'Rail_trips','Rail_oversize',
    'FEU_containers','TEU_containers','Ocean_breakbulk',
    'Notes'
  ];
  var rows = [head];

  Object.keys(group).forEach(function (k) {
    var g = group[k];
    var truck = _TRIP__calc_mode(g.pieces, opt.truck, opt.oversize_tol, 'truck');
    var rail  = _TRIP__calc_mode(g.pieces, opt.rail,  opt.oversize_tol, 'rail');
    var ocean = _TRIP__containers(g.pieces, opt, opt.oversize_tol);

    var notes = [].concat(truck.notes||[], rail.notes||[], ocean.notes||[]).filter(Boolean).join(' | ');

    rows.push([
      g.floor, g.material, g.supplier,
      truck.trips, truck.oversize_pieces,
      rail.trips,  rail.oversize_pieces,
      ocean.feu, ocean.teu, ocean.breakbulk,
      notes
    ]);
  });
  return rows;
}

/** Convenience: returns only the truck/rail/ocean trip totals (one row) */
function TRIP_COUNTS_TOTALS(aggJSON, optionsJSON) {
  var table = TRIP_COUNTS_TABLE(aggJSON, optionsJSON);
  var sums = {truck:0, rail:0, feu:0, teu:0, breakbulk:0};
  for (var i=1;i<table.length;i++){
    sums.truck += Number(table[i][3]||0);
    sums.rail  += Number(table[i][5]||0);
    sums.feu   += Number(table[i][7]||0);
    sums.teu   += Number(table[i][8]||0);
    sums.breakbulk += Number(table[i][9]||0);
  }
  return [
    ['Truck_trips','Rail_trips','FEU_containers','TEU_containers','Ocean_breakbulk'],
    [sums.truck, sums.rail, sums.feu, sums.teu, sums.breakbulk]
  ];
}

/* ==================== core logic ==================== */

function _TRIP__opts(optionsJSON){
  var o = {};
  try { o = (typeof optionsJSON==='string') ? JSON.parse(optionsJSON) : (optionsJSON||{}); } catch(e){ o = {}; }
  var tol = (typeof o.oversize_tol==='number' ? o.oversize_tol : 0.05);
  function set(dst, def){ for (var k in def){ if (def.hasOwnProperty(k) && (dst[k]==null)) dst[k]=def[k]; } return dst; }
  o.truck = set(o.truck||{}, {maxLen_ft:53, maxWidth_ft:8.5, maxHeight_ft:8.5, maxWeight_lb:48000, length_packing:false});
  o.rail  = set(o.rail ||{}, {maxLen_ft:62, maxWidth_ft:10.5, maxHeight_ft:11.6667, maxWeight_lb:182000, length_packing:false});
  o.feu   = set(o.feu  ||{}, {maxLen_ft:40, maxWidth_ft:8,   maxHeight_ft:8.5,   maxWeight_lb:48000, length_packing:false});
  o.teu   = set(o.teu  ||{}, {maxLen_ft:20, maxWidth_ft:8,   maxHeight_ft:8.5,   maxWeight_lb:48000, length_packing:false});
  o.oversize_tol = tol;
  o.container_strategy = o.container_strategy || 'best_of';
  return o;
}

function _TRIP__isOversize(piece, cap, tol){
  var f = 1 + (tol||0);
  return (piece.L_ft > cap.maxLen_ft * f) ||
         (piece.W_ft > cap.maxWidth_ft * f) ||
         (piece.H_ft > cap.maxHeight_ft * f) ||
         (piece.mass_lb > cap.maxWeight_lb);
}

function _TRIP__calc_mode(pieces, cap, tol, modeName){
  // expand counts into individuals (reasonable counts assumed; falls back if huge)
  var maxExpand = 2000;
  var expanded = [];
  var totalCount = 0;
  for (var i=0;i<pieces.length;i++){
    var p = pieces[i];
    totalCount += p.count;
    if (totalCount > maxExpand) { // fallback: weight-only on aggregated
      return _TRIP__calc_mode_weightOnly(pieces, cap, tol, modeName, ['Huge count; used weight-only']);
    }
    for (var c=0;c<p.count;c++){
      expanded.push({L_ft:p.L_ft, W_ft:p.W_ft, H_ft:p.H_ft, mass_lb:p.mass_lb});
    }
  }

  // classify oversize vs standard for this mode
  var standard = [], oversize = 0;
  for (i=0;i<expanded.length;i++){
    if (_TRIP__isOversize(expanded[i], cap, tol)) oversize++;
    else standard.push(expanded[i]);
  }

  // no standards → trips = oversize pieces (each needs a dedicated trip)
  if (!standard.length) return {trips: oversize, oversize_pieces: oversize, notes: oversize? [modeName+': oversize only'] : []};

  // pack standard pieces by weight (and optionally deck length)
  var trips = 0;
  if (cap.length_packing) {
    trips = _TRIP__pack_by_weight_and_length(standard, cap.maxWeight_lb, cap.maxLen_ft);
  } else {
    var totalW = 0;
    for (i=0;i<standard.length;i++) totalW += standard[i].mass_lb;
    trips = Math.ceil(totalW / cap.maxWeight_lb);
  }
  return {trips: trips + oversize, oversize_pieces: oversize, notes: []};
}

function _TRIP__calc_mode_weightOnly(pieces, cap, tol, modeName, baseNotes){
  var oversize = 0, stdWeight = 0;
  for (var i=0;i<pieces.length;i++){
    var p = pieces[i];
    var o = _TRIP__isOversize({L_ft:p.L_ft,W_ft:p.W_ft,H_ft:p.H_ft,mass_lb:p.mass_lb}, cap, tol);
    if (o) oversize += p.count;
    else stdWeight += p.count * p.mass_lb;
  }
  var tripsStd = Math.ceil(stdWeight / cap.maxWeight_lb);
  return {trips: tripsStd + oversize, oversize_pieces: oversize, notes: baseNotes||[]};
}

// Simple greedy 2-constraint packer (weight + length). Not perfect, but robust.
function _TRIP__pack_by_weight_and_length(pieces, maxW, maxL) {
  // sort by length desc (first-fit decreasing)
  var arr = pieces.slice().sort(function(a,b){ return (b.L_ft - a.L_ft) || (b.mass_lb - a.mass_lb); });
  var bins = []; // each bin: {w:usedWeight, L:usedLength}
  outer: for (var i=0;i<arr.length;i++){
    var it = arr[i];
    for (var b=0;b<bins.length;b++){
      if (bins[b].w + it.mass_lb <= maxW && bins[b].L + it.L_ft <= maxL) {
        bins[b].w += it.mass_lb; bins[b].L += it.L_ft; continue outer;
      }
    }
    // new bin
    bins.push({w: it.mass_lb, L: it.L_ft});
  }
  return bins.length;
}

/* ---------- containers (ocean) ---------- */

function _TRIP__containers(pieces, opt, tol) {
  var FEU = opt.feu, TEU = opt.teu;
  // expand
  var maxExpand = 2000, totalCount = 0;
  var expanded = [];
  for (var i=0;i<pieces.length;i++){
    var p = pieces[i];
    totalCount += p.count;
    if (totalCount > maxExpand) { // fallback to weight-only aggregate
      return _TRIP__containers_aggregate(pieces, opt, tol, ['Huge count; used weight-only']);
    }
    for (var c=0;c<p.count;c++){
      expanded.push({L_ft:p.L_ft, W_ft:p.W_ft, H_ft:p.H_ft, mass_lb:p.mass_lb});
    }
  }

  // classify per mode (ocean) oversize vs standard (for containers)
  var std = [], breakbulk = 0;
  for (i=0;i<expanded.length;i++){
    var ov = _TRIP__isOversize(expanded[i], FEU, tol) && _TRIP__isOversize(expanded[i], TEU, tol); // oversize for both FEU & TEU
    // NOTE: If it fits FEU or TEU by dims/weight, treat as standard (containerizable)
    if (ov) breakbulk++;
    else std.push(expanded[i]);
  }

  // choose container strategy for std pieces
  var res;
  if (opt.container_strategy === 'feu_only') {
    res = _TRIP__pack_containers(std, FEU);
    return {feu: res, teu: 0, breakbulk: breakbulk, notes: []};
  } else if (opt.container_strategy === 'teu_only') {
    res = _TRIP__pack_containers(std, TEU);
    return {feu: 0, teu: res, breakbulk: breakbulk, notes: []};
  } else {
    // best_of: compare all-FEU vs all-TEU; pick fewer boxes
    var feuOnly = _TRIP__pack_containers(std, FEU);
    var teuOnly = _TRIP__pack_containers(std, TEU);
    if (feuOnly <= Math.ceil(teuOnly/2)) {
      return {feu: feuOnly, teu: 0, breakbulk: breakbulk, notes: []};
    } else if (teuOnly < feuOnly) {
      return {feu: 0, teu: teuOnly, breakbulk: breakbulk, notes: []};
    } else {
      return {feu: feuOnly, teu: 0, breakbulk: breakbulk, notes: []};
    }
  }
}

function _TRIP__containers_aggregate(pieces, opt, tol, baseNotes){
  var FEU = opt.feu, TEU = opt.teu;
  var stdW = 0, breakbulk = 0;
  for (var i=0;i<pieces.length;i++){
    var p = pieces[i];
    var anyFits = !_TRIP__isOversize({L_ft:p.L_ft,W_ft:p.W_ft,H_ft:p.H_ft,mass_lb:p.mass_lb}, FEU, tol) ||
                  !_TRIP__isOversize({L_ft:p.L_ft,W_ft:p.W_ft,H_ft:p.H_ft,mass_lb:p.mass_lb}, TEU, tol);
    if (!anyFits) breakbulk += p.count;
    else stdW += p.count * p.mass_lb;
  }
  var feu = Math.ceil(stdW / FEU.maxWeight_lb);
  var teu = Math.ceil(stdW / TEU.maxWeight_lb);
  // choose “best_of”
  if (feu <= Math.ceil(teu/2)) return {feu:feu, teu:0, breakbulk:breakbulk, notes:baseNotes||[]};
  if (teu < feu)               return {feu:0,   teu:teu, breakbulk:breakbulk, notes:baseNotes||[]};
  return {feu:feu, teu:0, breakbulk:breakbulk, notes:baseNotes||[]};
}

function _TRIP__pack_containers(pieces, cap) {
  if (!pieces.length) return 0;
  // first-fit decreasing by mass (weight is usually governing), with optional length limit
  var considerLen = !!cap.length_packing;
  var arr = pieces.slice().sort(function(a,b){ return (b.mass_lb - a.mass_lb) || (b.L_ft - a.L_ft); });
  var bins = []; // {w, L}
  outer: for (var i=0;i<arr.length;i++){
    var it = arr[i];
    // ensure it fits per piece dims/weight
    if (_TRIP__isOversize(it, cap, 0)) { // tol handled earlier; here exact cap
      // Shouldn’t happen (filtered earlier), but guard anyway → own box
      bins.push({w:Math.min(it.mass_lb, cap.maxWeight_lb), L:Math.min(it.L_ft,cap.maxLen_ft)});
      continue;
    }
    for (var b=0;b<bins.length;b++){
      var okW = (bins[b].w + it.mass_lb <= cap.maxWeight_lb);
      var okL = (!considerLen) || (bins[b].L + it.L_ft <= cap.maxLen_ft);
      if (okW && okL) { bins[b].w += it.mass_lb; if (considerLen) bins[b].L += it.L_ft; continue outer; }
    }
    bins.push({w: it.mass_lb, L: considerLen ? it.L_ft : 0});
  }
  return bins.length;
}

function A4_SUPPLY_JOIN_JSON(aggJsonOrSheet, supplySheetName) {
  // Get A4 agg array (A4 = all floors)
  var arr;
  if (typeof aggJsonOrSheet === 'string' && aggJsonOrSheet.trim().startsWith('[')) {
    arr = JSON.parse(aggJsonOrSheet);
  } else {
    var ecSheet = (typeof aggJsonOrSheet === 'string' && aggJsonOrSheet) ? aggJsonOrSheet : '2.input_quantities';
    arr = JSON.parse(MATERIALS_AGG_JSON_A4(ecSheet));
  }
  // Load supplier table
  var sh = SpreadsheetApp.getActive().getSheetByName(supplySheetName || 'input_supply_data');
  if (!sh) throw new Error('Missing sheet: input_supply_data');
  var v = sh.getDataRange().getValues(); if (v.length<2) return JSON.stringify(arr);
  var h = v[0].map(String);
  function id(n){ var i=h.indexOf(n); if (i<0) throw new Error('Supply sheet missing column: '+n); return i; }
  var iType=id('Match_Type'), iVal=id('Match_Value'), iSup=id('Supplier'),
      iAddr=id('Address'), iCity=id('City'), iState=id('State'), iPost=id('Postal'), iCtry=id('Country'),
      iLat=id('Lat'), iLng=id('Lng'), iPri=id('Priority');
  // Build index
  var exact = {};     // element_id -> rows[]
  var regex = [];     // [{rx, row}]
  for (var r=1;r<v.length;r++){
    var row=v[r];
    var t=String(row[iType]||'').toLowerCase();
    var val=String(row[iVal]||'').trim();
    if (!val) continue;
    if (t==='element_id') {
      var key = val.toLowerCase();
      (exact[key] = exact[key] || []).push(row);
    } else {
      // compile regex, case-insensitive by default if not provided
      var rx;
      try {
        var hasFlags = /^\/.*\/[gimsuy]*$/.test(val);
        if (hasFlags) {
          var m = val.match(/^\/(.*)\/([gimsuy]*)$/); rx = new RegExp(m[1], m[2]);
        } else {
          var startsCI = val.indexOf('(?i)')===0;
          rx = new RegExp(startsCI? val.replace('(?i)','') : val, startsCI? 'i':'i');
        }
      } catch(e){ continue; }
      regex.push({rx:rx, row:row});
    }
  }
  // attach supplier to each group
  arr.forEach(function(g){
    var pick = null, bestPri = Infinity;
    // 1) exact element match
    var bucket = exact[String(g.element_id||'').toLowerCase()] || [];
    bucket.forEach(function(row){
      var pri = Number(row[iPri])||0;
      if (pri < bestPri) { bestPri = pri; pick=row; }
    });
    // 2) regex on material/family_type/base_material
    if (!pick) {
      var s1 = String(g.material||'');
      var s2 = String(g.family_type||'');
      var s3 = String(g.base_material||'');
      for (var j=0;j<regex.length;j++){
        var rr = regex[j];
        if (rr.rx.test(s1) || rr.rx.test(s2) || rr.rx.test(s3)) {
          var pri = Number(rr.row[iPri])||999;
          if (pri < bestPri) { bestPri = pri; pick = rr.row; }
        }
      }
    }
    if (pick) {
      var lat = Number(pick[iLat]), lng = Number(pick[iLng]);
      if ((!lat || !lng) && (pick[iAddr]||pick[iCity]||pick[iState]||pick[iPost]||pick[iCtry])) {
        var addr = [pick[iAddr],pick[iCity],pick[iState],pick[iPost],pick[iCtry]].filter(String).join(', ');
        var loc = _geocode(addr);
        if (loc){ lat=loc.lat; lng=loc.lng; }
      }
      g.supplier = String(pick[iSup]||'');
      g.sup_lat = lat||null; g.sup_lng = lng||null;
    } else {
      g.supplier = ''; g.sup_lat=null; g.sup_lng=null;
    }
  });
  return JSON.stringify(arr);
}
/**
Compute route miles for each grouped material using supplier coords from input_supply_data.
siteLat/siteLng = project site location.
aggJsonOrSheet = A4 agg JSON (string starting with '[') OR EC sheet name to auto-aggregate.
paramsJSON     = optional JSON for your A4 config.
@customfunction
 */
function A4_SUPPLY_ROUTE_TABLE(siteLat, siteLng, aggJsonOrSheet, paramsJSON, supplySheetName) {
  var joined = JSON.parse(A4_SUPPLY_JOIN_JSON(aggJsonOrSheet, supplySheetName||'input_supply_data'));
  var rows = [['Element ID','Material','Supplier','SupLat','SupLng',
               'Truck_pre_mi','Rail_mi','Ocean_mi','Truck_post_mi','Truck_all_mi','Total_mi','Notes']];

  for (var i=0;i<joined.length;i++){
    var g = joined[i];
    var supLat = Number(g.sup_lat), supLng = Number(g.sup_lng);
    if (!isFinite(supLat) || !isFinite(supLng)) {
      rows.push([g.element_id, g.material, g.supplier||'', '', '',
                 '', '', '', '', '', '', 'No supplier location']);
      continue;
    }

    // Sum legs via your existing helpers
    var tp = Number(A4_LEG_MILES(supLat,supLng, siteLat,siteLng, 'truck-pre', paramsJSON)||0);
    var rl = Number(A4_LEG_MILES(supLat,supLng, siteLat,siteLng, 'rail',       paramsJSON)||0);
    var oc = Number(A4_LEG_MILES(supLat,supLng, siteLat,siteLng, 'ocean',      paramsJSON)||0);
    var tpost = Number(A4_LEG_MILES(supLat,supLng, siteLat,siteLng, 'truck-post', paramsJSON)||0);
    var tall  = Number(A4_LEG_MILES(supLat,supLng, siteLat,siteLng, 'truck',    paramsJSON)||0);

    var total = (tall>0) ? tall : (tp + rl + oc + tpost);
    rows.push([
      g.element_id, g.material, g.supplier||'', supLat, supLng,
      _r1(tp), _r1(rl), _r1(oc), _r1(tpost), _r1(tall), _r1(total), ''
    ]);
  }
  return rows;
}
/***** ===== EMISSIONS FACTORS LOADER =====
Sheet: "A4_EF"
Required columns (case-insensitive):
  mode, ef_value, ef_unit
Where:
  mode ∈ {truck, rail, ocean}   // leg submodes 'truck-pre'/'truck-post' map to 'truck'
  ef_value = numeric
  ef_unit ∈ {'g/ton-mi','kg/ton-mi','g/ton-km','kg/ton-km'}
Optional column:
  notes
*******************************************/
function _EF_loadFromSheetOrDefaults() {
  var TAB = 'A4_EF';
  var out = {}; // canonicalMode -> {value, unit, notes}
  try {
    var sh = SpreadsheetApp.getActive().getSheetByName(TAB);
    if (sh) {
      var val = sh.getDataRange().getValues();
      if (val.length >= 2) {
        var head = val[0].map(function(h){return String(h).trim().toLowerCase();});
        var iMode = head.indexOf('mode');
        var iVal  = head.indexOf('ef_value');
        var iUnit = head.indexOf('ef_unit');
        var iNote = head.indexOf('notes');
        for (var r=1;r<val.length;r++){
          var row = val[r];
          var mode = String(row[iMode]||'').trim().toLowerCase();
          var v = Number(row[iVal]);
          var u = String(row[iUnit]||'').trim().toLowerCase();
          if (!mode || !isFinite(v) || !u) continue;
          out[mode] = {value:v, unit:u, notes: (iNote>=0? String(row[iNote]||'') : '')};
        }
      }
    }
  } catch(e){}
  // Defaults (literature-typical; override in sheet when ready)
  function setIfMissing(m,v,u,n){ if(!out[m]) out[m]={value:v,unit:u,notes:n||'default'}; }
  setIfMissing('truck', 161, 'g/ton-mi', 'Heavy-duty diesel truck');
  setIfMissing('rail',   23,  'g/ton-mi', 'Class I freight rail');
  setIfMissing('ocean',  10,  'g/ton-km', 'Container ship (slow steaming)');
  return out;
}

// Unit helpers
function _to_kg_per_metricton_mile(value, unit){
  // normalize EF → kg CO2e per metric-ton-mile
  unit = String(unit||'').toLowerCase();
  var v = Number(value);
  if (!isFinite(v)) return null;
  var KG_PER_G = 0.001;
  var MI_PER_KM = 0.621371;
  var METRIC_PER_SHORT = 0.907185; // metric ton per short ton

  if (unit === 'g/ton-mi')          return v*KG_PER_G;                  // ton = short or metric? We standardize on metric; assume "ton"=short-ton? No—treat sheet as explicit; use 'ton' ≡ metric.
  if (unit === 'kg/ton-mi')         return v;
  if (unit === 'g/ton-km')          return (v*KG_PER_G)/MI_PER_KM;
  if (unit === 'kg/ton-km')         return v/MI_PER_KM;

  // If someone feeds short-ton units, allow explicit labels:
  if (unit === 'g/shortton-mi')     return (v*KG_PER_G)/METRIC_PER_SHORT;
  if (unit === 'kg/shortton-mi')    return v/METRIC_PER_SHORT;
  if (unit === 'g/shortton-km')     return ((v*KG_PER_G)/MI_PER_KM)/METRIC_PER_SHORT;
  if (unit === 'kg/shortton-km')    return (v/MI_PER_KM)/METRIC_PER_SHORT;

  throw new Error('Unknown ef_unit "'+unit+'". Use g/ton-mi, kg/ton-mi, g/ton-km, or kg/ton-km.');
}

function _canonMode(legMode){
  legMode = String(legMode||'').toLowerCase();
  if (legMode.indexOf('truck')===0) return 'truck'; // truck, truck-pre, truck-post
  if (legMode === 'rail')  return 'rail';
  if (legMode === 'ocean') return 'ocean';
  return null;
}

/**
 * Spill table of A4 emissions by leg, with totals.
 *
 * @param {number} startLat
 * @param {number} startLng
 * @param {number} endLat
 * @param {number} endLng
 * @param {number} massQty       Material mass (numeric)
 * @param {string} massUnit      't' (metric tonne), 'short_ton', or 'kg'
 * @param {string|Object} params Optional JSON to pass through to A4_SEGMENTS (thresholds etc.)
 * @return {Array[]} rows: [Leg,Mode,Miles,Mass_t,EF_kg_per_t_mi,kgCO2e,Method,Notes]
 * @customfunction
 */
function A4_EMISSIONS_TABLE(startLat,startLng,endLat,endLng,massQty,massUnit,params){
  var ef = _EF_loadFromSheetOrDefaults();
  var table = A4_SEGMENTS(startLat,startLng,endLat,endLng, params);
  if (!table || table.length < 2) return [['Error','No legs found']];
  var mass_t = _normalizeMassToMetricTon(massQty, massUnit);
  var header = ['Leg','Mode','Miles','Mass_t','EF_kg_per_t_mi','kgCO2e','Method','Notes'];
  var out = [header];
  var total = 0;

  for (var i=1;i<table.length;i++){
    var row = table[i];
    var modeRaw = String(row[1]||'');
    var mode = _canonMode(modeRaw);
    var miles = Number(row[8]||0);
    var method = String(row[9]||'');
    var notes  = String(row[10]||'');

    if (!mode || miles<=0 || !isFinite(miles)) continue;
    var efRec = ef[mode];
    if (!efRec) continue;

    var ef_kg_per_t_mi = _to_kg_per_metricton_mile(efRec.value, efRec.unit);
    var kg = miles * mass_t * ef_kg_per_t_mi;
    total += kg;

    out.push([
      String(row[0]||i), // leg #
      mode,
      _round1(miles),
      _round3(mass_t),
      _round4(ef_kg_per_t_mi),
      _round1(kg),
      method,
      notes || efRec.notes || ''
    ]);
  }
  out.push(['TOTAL','','','', '', _round1(total),'','']);
  return out;
}

/**
 * Convenience: returns total A4 kgCO2e only.
 * @customfunction
 */
function A4_EMISSIONS_TOTAL(startLat,startLng,endLat,endLng,massQty,massUnit,params){
  var t = A4_EMISSIONS_TABLE(startLat,startLng,endLat,endLng,massQty,massUnit,params);
  if (!t || t.length<2) return 'No legs';
  var last = t[t.length-1];
  return Number(last[5]||0);
}

function _normalizeMassToMetricTon(qty, unit){
  var q = Number(qty);
  if (!isFinite(q) || q<=0) return 0;
  unit = String(unit||'t').toLowerCase().replace(/\s+/g,'');
  if (unit==='t' || unit==='tonne' || unit==='metricton' || unit==='metric_ton') return q;
  if (unit==='kg') return q/1000.0;
  if (unit==='short_ton' || unit==='shortton' || unit==='us_ton' || unit==='ton') return q*0.907185;
  throw new Error('Unknown massUnit "'+unit+'". Use t, kg, or short_ton.');
}

function _round1(x){ return Math.round(Number(x||0)*10)/10; }
function _round3(x){ return Math.round(Number(x||0)*1000)/1000; }
function _round4(x){ return Math.round(Number(x||0)*10000)/10000; }
/**
 * A4 summary by floor (kgCO2e), with per-mode ton-miles.
 * Uses MATERIALS_AGG_JSON(sheetName, mappingJSON) to aggregate materials,
 * reads supplier coords from the same sheet, and calls A4_SEGMENTS for routes.
 *
 * @param {string} sheetName
 * @param {number} siteLat
 * @param {number} siteLng
 * @param {string|Object} [mappingJSON]   // column names for supplier / coords, see below
 * @param {string|Object} [paramsJSON]    // thresholds for A4_SEGMENTS (optional)
 * @return {Array[]} spill table
 * @customfunction
 */
function A4_FLOOR_SUMMARY(sheetName, siteLat, siteLng, mappingJSON, paramsJSON){
  var agg = JSON.parse(MATERIALS_AGG_JSON(sheetName, mappingJSON||{})); // floor/material/dims/count/mass_lb_each/supplier
  var coordMap = _SUPPLIER_COORD_MAP(sheetName, mappingJSON||{});
  var ef = _EF_loadFromSheetOrDefaults();
  function efkg(mode){ return _to_kg_per_metricton_mile(ef[mode].value, ef[mode].unit); }
  var EF_TRUCK = efkg('truck'), EF_RAIL = efkg('rail'), EF_OCEAN = efkg('ocean');

  var floors = {}; // floor -> {mass_t, tm_truck, tm_rail, tm_ocean, notesMissing}
  var total = {mass_t:0, tm_truck:0, tm_rail:0, tm_ocean:0};
  var M2T = 1/2204.6226218;

  for (var i=0;i<agg.length;i++){
    var it = agg[i];
    var sup = String(it.supplier||it.material);
    var loc = coordMap[sup];
    if (!loc || !isFinite(loc.lat) || !isFinite(loc.lng)) {
      _ensureFloor(floors, it.floor).notesMissing = (floors[it.floor].notesMissing||0)+1;
      continue;
    }
    var mass_t = (Number(it.mass_lb_each)||0) * (Number(it.count)||0) * M2T;
    if (!(mass_t>0)) continue;

    var segs = A4_SEGMENTS(loc.lat, loc.lng, siteLat, siteLng, paramsJSON);
    var tm = {truck:0, rail:0, ocean:0};
    for (var r=1; r<segs.length; r++){
      var mode = String(segs[r][1]||'').toLowerCase();
      var miles = Number(segs[r][8]||0);
      if (!(miles>0)) continue;
      var canon = _A4F_canonMode(mode); // truck-pre/post → truck
      if (!canon) continue;
      tm[canon] += miles * mass_t;
    }

    var f = _ensureFloor(floors, it.floor);
    f.mass_t   += mass_t;
    f.tm_truck += tm.truck;
    f.tm_rail  += tm.rail;
    f.tm_ocean += tm.ocean;

    total.mass_t   += mass_t;
    total.tm_truck += tm.truck;
    total.tm_rail  += tm.rail;
    total.tm_ocean += tm.ocean;
  }

  var rows = [['Floor','Mass_t','TonMi_truck','TonMi_rail','TonMi_ocean','A4_kgCO2e','Notes']];
  Object.keys(floors).sort().forEach(function(fl){
    var f = floors[fl];
    var kg = f.tm_truck*EF_TRUCK + f.tm_rail*EF_RAIL + f.tm_ocean*EF_OCEAN;
    var note = f.notesMissing ? (f.notesMissing+' rows missing supplier coords') : '';
    rows.push([fl, _A4F_r3(f.mass_t), _A4F_r1(f.tm_truck), _A4F_r1(f.tm_rail), _A4F_r1(f.tm_ocean), _A4F_r1(kg), note]);
  });
  var totalKg = total.tm_truck*EF_TRUCK + total.tm_rail*EF_RAIL + total.tm_ocean*EF_OCEAN;
  rows.push(['TOTAL', _A4F_r3(total.mass_t), _A4F_r1(total.tm_truck), _A4F_r1(total.tm_rail), _A4F_r1(total.tm_ocean), _A4F_r1(totalKg), '']);
  return rows;
}

/**
 * Returns total A4 kgCO2e for the entire building (all floors).
 * Thin wrapper around A4_FLOOR_SUMMARY.
 *
 * @customfunction
 */
function A4_BUILDING_TOTAL_KG(sheetName, siteLat, siteLng, mappingJSON, paramsJSON){
  var t = A4_FLOOR_SUMMARY(sheetName, siteLat, siteLng, mappingJSON, paramsJSON);
  if (!t || t.length<2) return 0;
  var last = t[t.length-1];
  return Number(last[5]||0);
}

function _SUPPLIER_COORD_MAP(sheetName, mappingJSON){
  var sh = SpreadsheetApp.getActive().getSheetByName(String(sheetName||'').trim());
  if (!sh) throw new Error('Sheet "'+sheetName+'" not found.');
  var vals = sh.getDataRange().getValues();
  if (vals.length < 2) return {};
  var head = vals[0].map(function(h){ return String(h||'').trim(); });
  var map = _coordMapHeaders(head, mappingJSON);

  var out = {};
  for (var r=1;r<vals.length;r++){
    var row = vals[r];
    var supplier = _cell(row, head, map.supplier) || _cell(row, head, map.material); // fallback
    if (!supplier) continue;

    var lat = null, lng = null;
    var sCoord = _cell(row, head, map.supplier_coords);
    if (sCoord) {
      var m = String(sCoord).replace(/[^\d\.\-\,]/g,'').split(',');
      if (m.length===2) { lat = Number(m[0]); lng = Number(m[1]); }
    } else {
      lat = Number(_cell(row, head, map.supplier_lat));
      lng = Number(_cell(row, head, map.supplier_lng));
    }
    if (isFinite(lat) && isFinite(lng)) out[String(supplier)] = {lat:lat, lng:lng};
  }
  return out;
}

function _coordMapHeaders(head, mappingJSON){
  var user = {};
  try { user = (typeof mappingJSON==='string') ? JSON.parse(mappingJSON) : (mappingJSON||{}); } catch(e){}
  function find(names){
    if (!names) return null;
    if (typeof names === 'string') names = [names];
    for (var i=0;i<names.length;i++){
      var idx = _A4F_hdr(head, names[i]);
      if (idx>-1) return head[idx];
    }
    return null;
  }
  return {
    supplier:        user.supplier        || find(['Supplier','Vendor','Manufacturer']),
    supplier_lat:    user.supplier_lat    || find(['Supplier Lat','Supplier_Lat','Origin Lat','Supplier Latitude']),
    supplier_lng:    user.supplier_lng    || find(['Supplier Lng','Supplier_Lng','Origin Lng','Supplier Longitude']),
    supplier_coords: user.supplier_coords || find(['Supplier Coords','Origin Coords','Supplier Coordinate'])
    // material fallback so coord map still works if no Supplier col
    ,material:       user.material        || find(['Material','Type Name','Family and Type','Category'])
  };
}

/* small shared helpers (same style as above pieces) */
function _A4F_hdr(head, name){
  var t = String(name||'').toLowerCase();
  for (var i=0;i<head.length;i++) if (String(head[i]).trim().toLowerCase()===t) return i;
  var norm = t.replace(/[^a-z0-9]/g,'');
  for (i=0;i<head.length;i++){
    var h = String(head[i]).trim().toLowerCase().replace(/[^a-z0-9]/g,'');
    if (h===norm) return i;
  }
  return -1;
}
function _cell(row, head, hdrName){
  if (!hdrName) return null;
  for (var i=0;i<head.length;i++) if (head[i]===hdrName) return row[i];
  return null;
}
function _ensureFloor(fmap, floor){
  var key = String(floor||'Unspecified');
  if (!fmap[key]) fmap[key] = {mass_t:0, tm_truck:0, tm_rail:0, tm_ocean:0, notesMissing:0};
  return fmap[key];
}
function _A4F_canonMode(legMode){
  legMode = String(legMode||'').toLowerCase();
  if (legMode.indexOf('truck')===0) return 'truck';
  if (legMode==='rail')  return 'rail';
  if (legMode==='ocean') return 'ocean';
  return null;
}
function _A4F_r1(x){ return Math.round(Number(x||0)*10)/10; }
function _A4F_r3(x){ return Math.round(Number(x||0)*1000)/1000; }

/***** ============ A5 INSTALLATION (MVP) ============ *****
 * Outputs per-floor A5 = prelim + material-specific + waste
 * Works with your A4 stack + MATERIALS_AGG_JSON / TRIP_COUNTS_TABLE
 * No extra scopes beyond SpreadsheetApp; custom-function safe.
 ************************************************************/

/* ================= PUBLIC ENTRY POINTS ================= */

/**
 * A5 installation summary by floor.
 * @param {string=} sheetName  (materials sheet; blank → active sheet)
 * @param {number} siteLat
 * @param {number} siteLng
 * @param {string|Object=} mappingJSON  (same mapping used by MATERIALS_AGG_JSON)
 * @param {string|Object=} a4ParamsJSON (passed to A4_SEGMENTS if needed later)
 * @return {Array[]} rows: Floor, Phase, A5_prelim_kg, A5_material_kg, A5_waste_kg, A5_total_kg, Notes
 * @customfunction
 */
function A5_INSTALL_FLOOR_TABLE(sheetName, siteLat, siteLng, mappingJSON, a4ParamsJSON){
  var agg = JSON.parse(MATERIALS_AGG_JSON_A5(sheetName, mappingJSON||{})); // from your module
  var floors = _A5_loadFloors();
  var proj   = _A5_loadProject();
  var ef     = _A5_loadEF();
  var prelim = _A5_loadPrelim();
  var matFac = _A5_loadMatFactors();
  var waste  = _A5_loadWasteRates();

  // quick lookups
  var floorIdx = {};
  floors.forEach(function(f){ floorIdx[f.Floor]=f; });

  // per-floor accumulators
  var byFloor = {}; // key=Floor -> {phase, prelim_kg, mat_kg, waste_kg, notes:[]}
  function ensure(floor){
    var f = String(floor||'Unspecified');
    if (!byFloor[f]) {
      var ph = (floorIdx[f] && floorIdx[f].Phase) || 'both';
      byFloor[f] = {phase: ph, prelim_kg:0, mat_kg:0, waste_kg:0, notes:[]};
    }
    return byFloor[f];
  }

  // 1) PRELIMS → allocate to floors (area-weighted; optional height scaling)
  var sums = _A5_sumFloorsByPhase(floors);
  var prelimAlloc = _A5_computePrelims(prelim, floors, proj, ef, sums);
  prelimAlloc.alloc.forEach(function(row){
    var f = ensure(row.Floor);
    f.prelim_kg += row.kg;
  });

  // 2) MATERIAL-SPECIFIC (installation + consumables) using agg + mat factors
  // Optional: trip counts for drivers like TRUCK_TRIPS
  var tripsTbl = TRIP_COUNTS_TABLE(JSON.stringify(agg), /*options*/ null);
  var tripsIdx = _A5_indexTripsTable(tripsTbl); // floor|material -> {truck, rail, feu, teu}

  for (var i=0;i<agg.length;i++){
    var g = agg[i];
    var floor = String(g.floor||'Unspecified');
    var phase = (floorIdx[floor] && floorIdx[floor].Phase) || 'both';
    var acc = ensure(floor);

    var drivers = _A5_driversFromGroup(g, floors, floor); // mass_t, len_m, area_m2, vol_m3, count, time_hr_per_piece (0 default)
    var trip = tripsIdx[floor+'|'+String(g.material)] || {truck:0, rail:0, feu:0, teu:0};

    // apply all matching material-factor rows
    for (var j=0;j<matFac.length;j++){
      var mf = matFac[j];
      if (!_A5_phaseMatch(mf.phase, phase)) continue;
      if (!mf._rx.test(String(g.material))) continue;

      var qty = _A5_driverValue(mf.driver, drivers, trip); // driver scalar
      if (!(qty>0)) continue;

      var kg = _A5_toKgCO2e(qty, mf.intensity, mf.energy_type, ef);
      acc.mat_kg += kg;
    }
  }

  // 3) WASTE haul (transport only, per your scope)
  for (i=0;i<agg.length;i++){
    g = agg[i];
    floor = String(g.floor||'Unspecified');
    phase = (floorIdx[floor] && floorIdx[floor].Phase) || 'both';
    acc = ensure(floor);
    var wr = _A5_findWasteRate(waste, String(g.material), phase) || {rate:0, miles:proj.default_disposal_miles||25};
    var mass_t = (Number(g.mass_lb_each)||0) * (Number(g.count)||0) / 2204.6226218;
    if (mass_t>0 && wr.rate>0){
      var wasted_t = mass_t * (wr.rate/100);
      var miles = (wr.miles != null ? Number(wr.miles) : (proj.default_disposal_miles||25));
      var ef_w = ef['waste_truck_kg_per_ton_mile'] || 0.161; // fallback
      acc.waste_kg += wasted_t * miles * ef_w;
    }
  }

  // Emit rows
  var rows = [['Floor','Phase','A5_prelim_kg','A5_material_kg','A5_waste_kg','A5_total_kg','Notes']];
  Object.keys(byFloor).forEach(function(fl){
    var f = byFloor[fl];
    rows.push([fl, f.phase,
      _A5_r1(f.prelim_kg), _A5_r1(f.mat_kg), _A5_r1(f.waste_kg),
      _A5_r1(f.prelim_kg + f.mat_kg + f.waste_kg),
      f.notes.join(' | ')
    ]);
  });

  // total row
  var tPre=0,tMat=0,tWas=0;
  for (i=1;i<rows.length;i++){ tPre+=rows[i][2]; tMat+=rows[i][3]; tWas+=rows[i][4]; }
  rows.push(['TOTAL','', _A5_r1(tPre), _A5_r1(tMat), _A5_r1(tWas), _A5_r1(tPre+tMat+tWas), '']);
  return rows;
}

/** Whole-building A5 installation total (kgCO2e). @customfunction */
function A5_INSTALL_TOTAL_KG(sheetName, siteLat, siteLng, mappingJSON, a4ParamsJSON){
  var t = A5_INSTALL_FLOOR_TABLE(sheetName, siteLat, siteLng, mappingJSON, a4ParamsJSON);
  return (t && t.length>=2) ? Number(t[t.length-1][5]||0) : 0;
}

/** Substructure vs superstructure totals. @customfunction */
function A5_INSTALL_SUB_SUPER(sheetName, siteLat, siteLng, mappingJSON, a4ParamsJSON){
  var tbl = A5_INSTALL_FLOOR_TABLE(sheetName, siteLat, siteLng, mappingJSON, a4ParamsJSON);
  var head = tbl[0];
  var iPhase = 1, iPre=2, iMat=3, iWas=4;
  var sums = {sub:{pre:0,mat:0,was:0}, sup:{pre:0,mat:0,was:0}, other:{pre:0,mat:0,was:0}};
  for (var r=1; r<tbl.length-1; r++){
    var ph = String(tbl[r][iPhase]||'').toLowerCase();
    var b = (ph==='substructure')?sums.sub : (ph==='superstructure')?sums.sup : sums.other;
    b.pre += Number(tbl[r][iPre]||0); b.mat += Number(tbl[r][iMat]||0); b.was += Number(tbl[r][iWas]||0);
  }
  return [
    ['Phase','A5_prelim_kg','A5_material_kg','A5_waste_kg','A5_total_kg'],
    ['Substructure', _A5_r1(sums.sub.pre), _A5_r1(sums.sub.mat), _A5_r1(sums.sub.was), _A5_r1(sums.sub.pre+sums.sub.mat+sums.sub.was)],
    ['Superstructure', _A5_r1(sums.sup.pre), _A5_r1(sums.sup.mat), _A5_r1(sums.sup.was), _A5_r1(sums.sup.pre+sums.sup.mat+sums.sup.was)],
    ['Other/Unspecified', _A5_r1(sums.other.pre), _A5_r1(sums.other.mat), _A5_r1(sums.other.was), _A5_r1(sums.other.pre+sums.other.mat+sums.other.was)]
  ];
}

/* ================= LOADERS & HELPERS ================= */

function _A5_loadProject(){
  var sh = SpreadsheetApp.getActive().getSheetByName('A5_Project');
  var kv = {};
  if (!sh) return kv;
  var v = sh.getDataRange().getValues();
  for (var i=1;i<v.length;i++){
    var k = String(v[i][0]||'').trim(); if (!k) continue;
    var val = v[i][1];
    var n = Number(val);
    kv[k] = isFinite(n) ? n : val;
  }
  return kv;
}

function _A5_loadEF(){
  var sh = SpreadsheetApp.getActive().getSheetByName('A5_EF');
  var ef = {};
  if (!sh) return ef;
  var v = sh.getDataRange().getValues();
  for (var i=1;i<v.length;i++){
    var k = String(v[i][0]||'').trim(); if (!k) continue;
    var val = Number(v[i][1]);
    if (isFinite(val)) ef[k]=val;
  }
  return ef;
}

function _A5_loadFloors(){
  var sh = SpreadsheetApp.getActive().getSheetByName('A5_Floors');
  if (!sh) return [];
  var v = sh.getDataRange().getValues();
  var head = v[0].map(String);
  function idx(n){ return head.indexOf(n); }
  var iF=idx('Floor'), iA=idx('Area_m2'), iE=idx('Elevation_ft'), iP=idx('Phase');
  var out=[];
  for (var i=1;i<v.length;i++){
    var row=v[i]; if (!row[iF]) continue;
    out.push({Floor:String(row[iF]), Area_m2:Number(row[iA])||0, Elev_ft:Number(row[iE])||0, Phase:String(row[iP]||'both').toLowerCase()});
  }
  return out;
}

function _A5_loadPrelim(){
  var sh = SpreadsheetApp.getActive().getSheetByName('A5_Prelim');
  if (!sh) return [];
  var v = sh.getDataRange().getValues(), h=v[0].map(String);
  function id(n){ return h.indexOf(n); }
  var out=[];
  for (var i=1;i<v.length;i++){
    var r=v[i];
    if (!r[id('activity')]) continue;
    out.push({
      activity:String(r[id('activity')]),
      energy_type:String(r[id('energy_type')]),
      basis:String(r[id('basis')]).toLowerCase(), // per_day | per_m2_day | per_floor_day
      value:Number(r[id('value')])||0,
      phase:String(r[id('phase')]||'both').toLowerCase(),
      coverage_m2:Number(r[id('coverage_area_m2_per_unit')])||1e12,
      scale_by_height: String(r[id('scale_by_height')]||'').toString().toLowerCase()==='true'
    });
  }
  return out;
}

function _A5_loadMatFactors(){
  var sh = SpreadsheetApp.getActive().getSheetByName('A5_Material_Factors');
  if (!sh) return [];
  var v = sh.getDataRange().getValues(), h=v[0].map(String);
  function id(n){ return h.indexOf(n); }
  var out=[];
  for (var i=1;i<v.length;i++){
    var r=v[i]; if (!r[id('material_match')]) continue;
    var rxStr = String(r[id('material_match')]);
    var rx = new RegExp(rxStr.replace(/^\(\?i\)/,''), rxStr.indexOf('(?i)')===0?'i':'');
    out.push({
      _rx: rx,
      activity: String(r[id('activity')]),
      driver: String(r[id('driver')]).toUpperCase(), // COUNT, MASS_T, VOLUME_M3, AREA_M2, LENGTH_M, TIME_HR_PER_PIECE, TRUCK_TRIPS, RAIL_TRIPS, FEU_CONTAINERS, TEU_CONTAINERS
      intensity: Number(r[id('intensity')])||0,
      energy_type: String(r[id('energy_type')]),
      phase: String(r[id('phase')]||'both').toLowerCase()
    });
  }
  return out;
}

function _A5_loadWasteRates(){
  var sh = SpreadsheetApp.getActive().getSheetByName('A5_Waste_Rates');
  if (!sh) return [];
  var v = sh.getDataRange().getValues(), h=v[0].map(String);
  function id(n){ return h.indexOf(n); }
  var out=[];
  for (var i=1;i<v.length;i++){
    var r=v[i]; if (!r[id('material_match')]) continue;
    var rxStr = String(r[id('material_match')]);
    var rx = new RegExp(rxStr.replace(/^\(\?i\)/,''), rxStr.indexOf('(?i)')===0?'i':'');
    out.push({
      _rx: rx,
      rate: Number(r[id('waste_rate_pct')])||0,
      miles: r[id('disposal_miles')]!=='' ? Number(r[id('disposal_miles')]) : null,
      phase: String(r[id('phase')]||'both').toLowerCase()
    });
  }
  return out;
}

/* -------- prelims allocator -------- */
function _A5_sumFloorsByPhase(floors){
  var s={both:{A:0,H:0}, sub:{A:0,H:0}, super:{A:0,H:0}};
  for (var i=0;i<floors.length;i++){
    var f=floors[i], A=f.Area_m2||0, H=Math.max(0, Number(f.Elev_ft)||0);
    var k = (f.Phase==='substructure')?'sub':(f.Phase==='superstructure')?'super':'both';
    s[k].A += A; s[k].H = Math.max(s[k].H, H);
  }
  return s;
}
function _A5_computePrelims(prelim, floors, proj, ef, sums){
  var allocRows = [];
  function daysForPhase(ph){
    return (ph==='substructure') ? (proj.substructure_days||0) : (ph==='superstructure') ? (proj.superstructure_days||0) : ((proj.substructure_days||0)+(proj.superstructure_days||0));
  }
  for (var i=0;i<prelim.length;i++){
    var p = prelim[i];
    var days = daysForPhase(p.phase);
    if (!(days>0) || !(p.value>0)) continue;

    // total energy/fuel for the project/phase
    var totalUnits = 0;
    if (p.basis==='per_day')            totalUnits = p.value * days;
    else if (p.basis==='per_floor_day') totalUnits = p.value * days * floors.filter(function(f){return _A5_phaseMatch(p.phase,f.Phase)}).length;
    else if (p.basis==='per_m2_day')    totalUnits = p.value * days * floors.filter(function(f){return _A5_phaseMatch(p.phase,f.Phase)}).map(function(f){return f.Area_m2||0;}).reduce(function(a,b){return a+b;},0);
    else continue;

    // number of parallel units by coverage
    var areaPhase = floors.filter(function(f){return _A5_phaseMatch(p.phase,f.Phase)}).map(function(f){return f.Area_m2||0;}).reduce(function(a,b){return a+b;},0);
    var unitsCount = Math.max(1, Math.ceil(areaPhase / (p.coverage_m2 || 1e12)));
    totalUnits *= unitsCount;

    // convert to kg
    var kg = _A5_toKgCO2e(totalUnits, 1, p.energy_type, ef);

    // allocate to floors (area-weighted; optionally height-scaled)
    var maxH = floors.filter(function(f){return _A5_phaseMatch(p.phase,f.Phase)}).map(function(f){return Math.max(0,Number(f.Elev_ft)||0);}).reduce(function(a,b){return Math.max(a,b);},0) || 1;
    var denom = 0;
    var weights = floors.map(function(f){
      if (!_A5_phaseMatch(p.phase,f.Phase)) return 0;
      var w = (f.Area_m2||0);
      if (p.scale_by_height) w *= ((Math.max(0,Number(f.Elev_ft)||0))/maxH || 0);
      denom += w; return w;
    });
    if (denom<=0) denom=1;
    for (var f=0; f<floors.length; f++){
      if (!_A5_phaseMatch(p.phase,floors[f].Phase)) continue;
      var share = weights[f]/denom;
      allocRows.push({Floor:floors[f].Floor, kg: kg*share});
    }
  }
  return {alloc: allocRows};
}

/* -------- material drivers & trips -------- */
function _A5_indexTripsTable(tbl){
  var idx={}; if (!tbl || tbl.length<2) return idx;
  for (var i=1;i<tbl.length;i++){
    var r=tbl[i]; var key = String(r[0])+'|'+String(r[1]); // Floor|Material
    idx[key]={truck:Number(r[3])||0, rail:Number(r[5])||0, feu:Number(r[7])||0, teu:Number(r[8])||0};
  }
  return idx;
}

function _A5_driversFromGroup(g, floors, floorName){
  var mass_t = (Number(g.mass_lb_each)||0) * (Number(g.count)||0) / 2204.6226218;
  var L_m = (Number(g.L_ft)||0) * 0.3048;
  var W_m = (Number(g.W_ft)||0) * 0.3048;
  var H_m = (Number(g.H_ft)||0) * 0.3048;
  var area_m2 = L_m * W_m * (Number(g.count)||0);
  var vol_m3  = L_m * W_m * H_m * (Number(g.count)||0);
  var len_m   = L_m * (Number(g.count)||0);
  var floorRec = floors.find(function(f){ return String(f.Floor)===String(floorName); });
  var area_floor_m2 = floorRec ? (Number(floorRec.Area_m2)||0) : 0;
  return {
    COUNT: Number(g.count)||0,
    MASS_T: mass_t,
    VOLUME_M3: vol_m3,
    AREA_M2: area_m2,
    AREA_M2_FLOOR: area_floor_m2,
    LENGTH_M: len_m,
    TIME_HR_PER_PIECE: 0 // leave 0 by default; can extend later
  };
}

function _A5_driverValue(name, d, trips){
  name = String(name||'').toUpperCase();
  if (name==='TRUCK_TRIPS') return trips.truck||0;
  if (name==='RAIL_TRIPS')  return trips.rail||0;
  if (name==='FEU_CONTAINERS') return trips.feu||0;
  if (name==='TEU_CONTAINERS') return trips.teu||0;
  return Number(d[name]||0);
}

/* -------- conversions & misc -------- */
function _A5_toKgCO2e(qty, intensity, energy_type, ef){
  var units = qty * intensity;
  var f = ef[String(energy_type)] || 0;
  if (String(energy_type)==='direct_kgco2e') return units; // already kg
  return units * f;
}
function _A5_phaseMatch(rowPhase, targetPhase){
  rowPhase = String(rowPhase||'both').toLowerCase();
  targetPhase = String(targetPhase||'both').toLowerCase();
  return (rowPhase==='both' || targetPhase==='both' || rowPhase===targetPhase);
}
function _A5_r1(x){ return Math.round(Number(x||0)*10)/10; }
// ===== END OF MODULES =====
