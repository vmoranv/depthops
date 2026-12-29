const byId = (id) => document.getElementById(id);
const poses = { normal: '正常', bend: '弯腰 / 蹲下', fall: '倒地', intrusion: '闯入', unknown: '未知' };
const levels = { HIGH: '高危', WARN: '预警' };
const localTime = new Intl.DateTimeFormat('zh-CN', { dateStyle: 'medium', timeStyle: 'medium', hour12: false });

function formatTime(timestamp) {
  const date = new Date(timestamp);
  return Number.isNaN(date.getTime()) ? '时间未知' : localTime.format(date);
}

function show(id, text, tone = '') {
  const node = byId(id);
  if (node.textContent !== text) node.textContent = text;
  node.dataset.tone = tone;
}

async function request(path, options = {}) {
  const response = await fetch('/api/' + path, { cache: 'no-store', signal: AbortSignal.timeout(4500), ...options });
  if (!response.ok) {
    const error = new Error(response.statusText);
    error.status = response.status;
    throw error;
  }
  return response.json();
}

async function loadHealth() {
  try {
    const health = await request('health');
    const ok = health.status === 'ok';
    show('api-status', ok ? '在线' : '异常', ok ? 'ok' : 'warn');
    show('mqtt-status', health.mqtt_connected ? '已连接' : '已断开', health.mqtt_connected ? 'ok' : 'warn');
  } catch {
    show('api-status', '连接失败', 'high');
    show('mqtt-status', '未知');
  }
}

const enter = byId('enter');
const exit = byId('exit');
const hint = byId('config-message').textContent;
let config;
let saving = false;
let editing = false;
let configRequest = 0;

function displayConfig(value) {
  const armed = Boolean(value.is_armed);
  show('arming-status', armed ? '已布防' : '已撤防', armed ? 'ok' : 'warn');
  show('arming', armed ? '撤防' : '布防');
  show('conditions', '连续 ' + value.consecutive_frames + ' 帧触发 · 冷却 ' + value.cooldown_sec + ' 秒');
  if (!editing) {
    enter.value = value.enter_thresh;
    exit.value = value.exit_thresh;
  }
  config = value;
  byId('save').disabled = !editing;
  byId('fields').disabled = byId('arming').disabled = false;
}

async function loadConfig() {
  if (saving) return;
  const token = ++configRequest;
  try {
    const value = await request('config');
    if (token !== configRequest) return;
    if (config && value.config_version !== config.config_version) {
      show('config-message', editing ? '配置已更新，请核对当前输入后再保存。' : hint, editing ? 'warn' : '');
    } else if (!config) {
      show('config-message', hint);
    }
    displayConfig(value);
  } catch {
    if (token !== configRequest) return;
    config = null;
    byId('fields').disabled = byId('arming').disabled = true;
    show('arming-status', '未知', 'warn');
    show('conditions', '配置读取失败，正在重试。');
  }
}

async function updateConfig(toggle) {
  if (!config || saving) return;
  saving = true;
  configRequest++;
  byId('fields').disabled = byId('arming').disabled = true;
  show('config-message', '正在提交…');
  const { is_armed, enter_thresh, exit_thresh, consecutive_frames, cooldown_sec, config_version } = config;
  const changes = {
    is_armed: toggle ? !is_armed : Boolean(is_armed),
    enter_thresh: toggle ? enter_thresh : enter.valueAsNumber,
    exit_thresh: toggle ? exit_thresh : exit.valueAsNumber,
    consecutive_frames,
    cooldown_sec,
    config_version,
  };
  try {
    const updated = await request('arming', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(changes),
    });
    if (!toggle) editing = false;
    displayConfig(updated);
    show('config-message', editing ? '布防状态已更新，阈值待保存。' : '配置已保存。', 'ok');
  } catch (error) {
    saving = false;
    await loadConfig();
    const reason = error.status === 409 ? '配置版本冲突' : '提交失败';
    const current = config
      ? '当前进入 ' + config.enter_thresh + '，退出 ' + config.exit_thresh + '，请核对后重试。'
      : '请稍后重试。';
    show('config-message', reason + '。' + current, 'warn');
    return;
  }
  saving = false;
}

byId('arming').onclick = () => updateConfig(true);
byId('thresholds').oninput = () => {
  editing = true;
  byId('save').disabled = false;
  show('config-message', hint);
  enter.setCustomValidity(enter.valueAsNumber <= exit.valueAsNumber ? '进入阈值须高于退出阈值。' : '');
};
byId('thresholds').onsubmit = (event) => {
  event.preventDefault();
  if (editing) updateConfig(false);
};

const table = byId('alarms');
const titles = Array.from(document.querySelectorAll('th'), (th) => th.textContent);
const pending = new Set();
let page = 1;
let alarmRequest = 0;
let displayed = '';

async function acknowledge(id, button) {
  if (pending.has(id)) return;
  pending.add(id);
  button.disabled = true;
  try {
    await request('alarms/' + id + '/ack', { method: 'POST' });
    show('history-message', '已确认告警 #' + id, 'ok');
    await loadAlarms();
  } catch {
    show('history-message', '告警 #' + id + ' 确认失败，请重试。', 'high');
  } finally {
    pending.delete(id);
    const current = byId('ack-' + id);
    if (current) current.disabled = false;
  }
}

function alarmRow(item) {
  const row = document.createElement('tr');
  const depth = item.depth_score == null ? '—' : item.depth_score.toFixed(2) + (item.is_near ? ' · 近距' : '');
  const values = [
    formatTime(item.timestamp),
    item.device_id,
    levels[item.alarm_level] ?? item.alarm_level,
    poses[item.pose_label] ?? item.pose_label,
    depth,
    '已确认',
  ];
  values.forEach((value, i) => {
    const cell = row.insertCell();
    cell.dataset.title = titles[i];
    cell.textContent = value;
  });
  row.cells[2].dataset.tone = item.alarm_level === 'HIGH' ? 'high' : 'warn';
  if (!item.handled) {
    const button = document.createElement('button');
    button.id = 'ack-' + item.id;
    button.textContent = '确认告警';
    button.setAttribute('aria-label', '确认告警 #' + item.id);
    button.disabled = pending.has(item.id);
    button.onclick = () => acknowledge(item.id, button);
    row.lastElementChild.replaceChildren(button);
  }
  return row;
}

async function loadAlarms() {
  const token = ++alarmRequest;
  const level = byId('level').value;
  const params = new URLSearchParams({ page, page_size: 10 });
  if (level) params.set('level', level);
  try {
    const { items, total, page_size } = await request('alarms?' + params);
    if (token !== alarmRequest) return;
    const pages = Math.ceil(total / page_size);
    const signature = items.map((item) => item.id + '/' + item.handled).join(',');
    if (signature !== displayed) {
      const focused = table.contains(document.activeElement) && document.activeElement.id;
      table.replaceChildren(...items.map(alarmRow));
      if (focused) byId(focused)?.focus({ preventScroll: true });
      displayed = signature;
    }
    show('alarm-count', '共 ' + total + ' 条');
    show('page', pages ? page + ' / ' + pages : '—');
    byId('prev').disabled = page <= 1;
    byId('next').disabled = page >= pages;
    byId('empty').hidden = items.length > 0;
    show('empty', level ? '暂无符合所选级别的告警' : '暂无告警记录');
  } catch {
    if (token !== alarmRequest) return;
    byId('empty').hidden = false;
    show('empty', '告警读取失败，正在重试。', 'warn');
  }
}

function changePage(next) {
  page = next;
  displayed = '';
  table.replaceChildren();
  byId('empty').hidden = false;
  byId('prev').disabled = byId('next').disabled = true;
  show('empty', '正在读取告警记录…');
  show('page', '—');
  show('alarm-count', '');
  show('history-message', '');
  loadAlarms();
}
byId('level').onchange = () => changePage(1);
byId('prev').onclick = () => changePage(page - 1);
byId('next').onclick = () => changePage(page + 1);
byId('dismiss').onclick = () => {
  byId('notice').hidden = true;
};

function connect(delay = 1000) {
  const protocol = location.protocol === 'https:' ? 'wss:' : 'ws:';
  const socket = new WebSocket(protocol + '//' + location.host + '/ws/events');
  socket.onopen = () => {
    delay = 1000;
    show('ws-status', '已连接', 'ok');
    loadAlarms();
  };
  socket.onclose = () => {
    show('ws-status', '轮询中', 'warn');
    setTimeout(() => connect(Math.min(delay * 2, 15000)), delay);
  };
  socket.onmessage = (event) => {
    let message;
    try {
      message = JSON.parse(event.data);
    } catch {
      return;
    }
    const { type, data } = message ?? {};
    if (!data || (type !== 'alarm' && type !== 'state')) return;
    const summary = [formatTime(data.timestamp), data.device_id, poses[data.pose_label] ?? data.pose_label];
    if (data.is_near) summary.push('近距');
    if (type === 'alarm') {
      show('latest', levels[data.alarm_level] + '告警 · ' + summary.join(' · '));
      byId('notice').dataset.tone = data.alarm_level === 'HIGH' ? 'high' : 'warn';
      byId('notice').hidden = false;
      byId('recognition').hidden = true;
      loadAlarms();
      return;
    }
    show('recognition', '最近识别 · ' + summary.join(' · '));
    byId('recognition').hidden = false;
  };
}

function refresh() {
  loadHealth();
  loadConfig();
  loadAlarms();
}
refresh();
setInterval(refresh, 5000);
connect();
