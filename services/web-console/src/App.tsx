import { RefreshCw } from 'lucide-react';
import { useCallback, useEffect, useRef, useState } from 'react';
import {
  type Alarm,
  type AlarmPage,
  type Config,
  formatTime,
  levels,
  poses,
  request,
  type Tone,
  toneClass,
} from '@/api';
import { AlarmHistory } from '@/components/AlarmHistory';
import { ConfigPanel } from '@/components/ConfigPanel';
import { Button } from '@/components/ui/button';
import { Card, CardContent } from '@/components/ui/card';

type Health = { api: string; apiTone: Tone; mqtt: string; mqttTone: Tone; ws: string; wsTone: Tone };
const PAGE_SIZE = 10;

export default function App() {
  const [health, setHealth] = useState<Health>({
    api: '检查中',
    apiTone: '',
    mqtt: '检查中',
    mqttTone: '',
    ws: '连接中',
    wsTone: '',
  });
  const [config, setConfig] = useState<Config | null>(null);
  const [alarms, setAlarms] = useState<Alarm[]>([]);
  const [total, setTotal] = useState(0);
  const [page, setPage] = useState(1);
  const [level, setLevel] = useState('');
  const [loading, setLoading] = useState(true);
  const [message, setMessage] = useState('');
  const [pending, setPending] = useState<Set<number>>(new Set());
  const [notice, setNotice] = useState<{ text: string; tone: Tone } | null>(null);
  const [recognition, setRecognition] = useState('');
  const [refreshKey, setRefreshKey] = useState(0);
  const loadHealth = useCallback(async () => {
    try {
      const value = await request<{ status: string; mqtt_connected: boolean }>('health');
      const ok = value.status === 'ok';
      setHealth((current) => ({
        ...current,
        api: ok ? '在线' : '异常',
        apiTone: ok ? 'ok' : 'warn',
        mqtt: value.mqtt_connected ? '已连接' : '已断开',
        mqttTone: value.mqtt_connected ? 'ok' : 'warn',
      }));
    } catch {
      setHealth((current) => ({ ...current, api: '连接失败', apiTone: 'high', mqtt: '未知', mqttTone: '' }));
    }
  }, []);

  const loadConfig = useCallback(async () => {
    try {
      setConfig(await request<Config>('config'));
    } catch {
      setConfig(null);
    }
  }, []);

  const loadAlarms = useCallback(async () => {
    const params = new URLSearchParams({ page: String(page), page_size: String(PAGE_SIZE) });
    if (level) params.set('level', level);
    setLoading(true);
    try {
      const data = await request<AlarmPage>(`alarms?${params}`);
      setAlarms(data.items);
      setTotal(data.total);
    } catch {
      setAlarms([]);
      setTotal(0);
      setMessage('告警读取失败，正在重试。');
    } finally {
      setLoading(false);
    }
  }, [page, level]);

  useEffect(() => {
    void loadHealth();
    void loadConfig();
  }, [loadHealth, loadConfig]);

  useEffect(() => {
    void refreshKey;
    void loadAlarms();
  }, [loadAlarms, refreshKey]);

  useEffect(() => {
    const timer = window.setInterval(() => {
      void loadHealth();
      void loadConfig();
      void loadAlarms();
    }, 5000);
    return () => window.clearInterval(timer);
  }, [loadHealth, loadConfig, loadAlarms]);
  const loadAlarmsRef = useRef(loadAlarms);
  loadAlarmsRef.current = loadAlarms;

  async function acknowledge(id: number) {
    if (pending.has(id)) return;
    setPending((current) => new Set(current).add(id));
    try {
      await request(`alarms/${id}/ack`, { method: 'POST' });
      setMessage(`已确认告警 #${id}`);
      setRefreshKey((value) => value + 1);
    } catch {
      setMessage(`告警 #${id} 确认失败，请重试。`);
    } finally {
      setPending((current) => {
        const next = new Set(current);
        next.delete(id);
        return next;
      });
    }
  }

  useEffect(() => {
    let delay = 1000;
    let socket: WebSocket | null = null;
    let timer: number | undefined;
    let stopped = false;
    function connect() {
      const protocol = location.protocol === 'https:' ? 'wss:' : 'ws:';
      socket = new WebSocket(`${protocol}//${location.host}/ws/events`);
      socket.onopen = () => {
        delay = 1000;
        setHealth((current) => ({ ...current, ws: '已连接', wsTone: 'ok' }));
        void loadAlarmsRef.current();
      };
      socket.onclose = () => {
        if (stopped) return;
        setHealth((current) => ({ ...current, ws: '轮询中', wsTone: 'warn' }));
        timer = window.setTimeout(connect, delay);
        delay = Math.min(delay * 2, 15000);
      };
      socket.onmessage = (event) => {
        let parsed: { type?: string; data?: Record<string, unknown> };
        try {
          parsed = JSON.parse(event.data);
        } catch {
          return;
        }
        const { type, data } = parsed ?? {};
        if (!data || (type !== 'alarm' && type !== 'state')) return;
        const summary = [
          formatTime(String(data.timestamp)),
          data.device_id,
          poses[String(data.pose_label)] ?? data.pose_label,
        ];
        if (data.is_near) summary.push('近距');
        if (type === 'alarm') {
          const label = levels[String(data.alarm_level)] ?? data.alarm_level;
          setNotice({
            text: `${label}告警 · ${summary.join(' · ')}`,
            tone: data.alarm_level === 'HIGH' ? 'high' : 'warn',
          });
          setRefreshKey((value) => value + 1);
          return;
        }
        setRecognition(`最近识别 · ${summary.join(' · ')}`);
      };
    }
    connect();
    return () => {
      stopped = true;
      if (timer) window.clearTimeout(timer);
      socket?.close();
    };
  }, []);
  return (
    <div className="min-h-screen bg-background">
      <header className="border-b border-border bg-card">
        <div className="mx-auto flex max-w-6xl flex-wrap items-center justify-between gap-4 px-4 py-4 sm:px-6">
          <div className="flex items-center gap-3">
            <span className="flex h-9 w-9 items-center justify-center rounded-full border-4 border-primary text-xs font-bold text-primary">
              DO
            </span>
            <h1 className="text-lg font-semibold tracking-tight">
              <span className="mr-2 text-2xl font-black tracking-tighter text-primary">DepthOps</span>
              智能值守
            </h1>
          </div>
          <ul
            className="flex flex-wrap items-center gap-x-5 gap-y-1 text-sm text-muted-foreground"
            aria-label="连接状态"
          >
            <li>
              控制 API <strong className={toneClass(health.apiTone)}>{health.api}</strong>
            </li>
            <li>
              MQTT <strong className={toneClass(health.mqttTone)}>{health.mqtt}</strong>
            </li>
            <li>
              事件推送 <strong className={toneClass(health.wsTone)}>{health.ws}</strong>
            </li>
          </ul>
        </div>
      </header>
      <main className="mx-auto max-w-6xl space-y-6 px-4 py-6 sm:px-6">
        <ConfigPanel config={config} onConfig={setConfig} />
        {notice && (
          <Card className={notice.tone === 'high' ? 'border-destructive/40 bg-red-50' : 'border-amber-300 bg-amber-50'}>
            <CardContent className="flex flex-wrap items-center justify-between gap-3 p-4">
              <p className="font-medium" role="alert">
                {notice.text}
              </p>
              <Button type="button" variant="outline" size="sm" onClick={() => setNotice(null)}>
                关闭提示
              </Button>
            </CardContent>
          </Card>
        )}
        {recognition && <p className="text-sm text-muted-foreground">{recognition}</p>}
        <AlarmHistory
          alarms={alarms}
          total={total}
          page={page}
          pageSize={PAGE_SIZE}
          level={level}
          loading={loading}
          message={message}
          pending={pending}
          onLevel={(value) => {
            setLevel(value);
            setPage(1);
            setMessage('');
          }}
          onPage={(next) => {
            setPage(next);
            setMessage('');
          }}
          onAck={(id) => void acknowledge(id)}
        />
        <div className="flex justify-end">
          <Button type="button" variant="ghost" size="sm" onClick={() => setRefreshKey((value) => value + 1)}>
            <RefreshCw className="h-4 w-4" />
            刷新
          </Button>
        </div>
      </main>
    </div>
  );
}
