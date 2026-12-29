export type Tone = 'ok' | 'warn' | 'high' | '';

export type Config = {
  is_armed: boolean;
  enter_thresh: number;
  exit_thresh: number;
  consecutive_frames: number;
  cooldown_sec: number;
  config_version: number;
};

export type Alarm = {
  id: number;
  timestamp: string;
  device_id: string;
  alarm_level: string;
  pose_label: string;
  depth_score: number | null;
  is_near: boolean;
  handled: boolean;
};

export type AlarmPage = { items: Alarm[]; total: number; page_size: number };

export class RequestError extends Error {
  status: number;
  constructor(message: string, status: number) {
    super(message);
    this.status = status;
  }
}

export async function request<T>(path: string, options: RequestInit = {}): Promise<T> {
  const response = await fetch(`/api/${path}`, {
    cache: 'no-store',
    signal: AbortSignal.timeout(4500),
    ...options,
  });
  if (!response.ok) {
    throw new RequestError(response.statusText, response.status);
  }
  return response.json() as Promise<T>;
}

export const poses: Record<string, string> = {
  normal: '正常',
  bend: '弯腰 / 蹲下',
  fall: '倒地',
  intrusion: '闯入',
  unknown: '未知',
};

export const levels: Record<string, string> = { HIGH: '高危', WARN: '预警' };
export const levelVariants: Record<string, 'destructive' | 'warning'> = { HIGH: 'destructive', WARN: 'warning' };
export const localTime = new Intl.DateTimeFormat('zh-CN', {
  dateStyle: 'medium',
  timeStyle: 'medium',
  hour12: false,
});

export function formatTime(timestamp: string): string {
  const date = new Date(timestamp);
  return Number.isNaN(date.getTime()) ? '时间未知' : localTime.format(date);
}

export function toneClass(tone: Tone): string {
  if (tone === 'ok') return 'text-primary';
  if (tone === 'warn') return 'text-warning';
  if (tone === 'high') return 'text-destructive';
  return 'text-muted-foreground';
}
