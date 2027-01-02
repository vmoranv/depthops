import { useState } from 'react';
import { type Config, request, type Tone } from '@/api';
import { Badge } from '@/components/ui/badge';
import { Button } from '@/components/ui/button';
import { Card, CardContent, CardHeader, CardTitle } from '@/components/ui/card';
import { Input, Label } from '@/components/ui/input';

const HINT = '相对逆深度范围 0–1，进入阈值须高于退出阈值。';

export function ConfigPanel({
  config,
  onConfig,
}: {
  config: Config | null;
  onConfig: (config: Config | null) => void;
}) {
  const [draft, setDraft] = useState<{
    enter: string;
    exit: string;
  } | null>(null);

  const [saving, setSaving] = useState(false);

  const editing = draft !== null;

  const enter =
    draft?.enter ?? (config ? String(config.enter_thresh) : '');

  const exit =
    draft?.exit ?? (config ? String(config.exit_thresh) : '');
  const [message, setMessage] = useState(HINT);
  const [tone, setTone] = useState<Tone>('');


  async function update(toggle: boolean) {
    if (!config || saving) return;
    const nextEnter = toggle ? config.enter_thresh : Number(enter);
    const nextExit = toggle ? config.exit_thresh : Number(exit);
    if (
      !toggle &&
      (
        enter.trim() === '' ||
        exit.trim() === '' ||
        !Number.isFinite(nextEnter) ||
        !Number.isFinite(nextExit) ||
        nextEnter < 0 ||
        nextEnter > 1 ||
        nextExit < 0 ||
        nextExit > 1
      )
    ) {
      setMessage('请输入 0–1 范围内的有效数值。');
      setTone('high');
      return;
    }

    if (!toggle && nextEnter <= nextExit) {
      setMessage('进入阈值须高于退出阈值。');
      setTone('high');
      return;
    }
    setSaving(true);
    setMessage('正在提交…');
    setTone('');
    const changes = {
      is_armed: toggle ? !config.is_armed : config.is_armed,
      enter_thresh: nextEnter,
      exit_thresh: nextExit,
      consecutive_frames: config.consecutive_frames,
      cooldown_sec: config.cooldown_sec,
      config_version: config.config_version,
    };
    try {
      const updated = await request<Config>('arming', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify(changes),
      });
      onConfig(updated);

      if (!toggle) {
        setDraft(null);
      }

      setSaving(false);

      setMessage(
        toggle && editing
          ? '布防状态已更新，阈值待保存。'
          : '配置已保存。'
      );

      setTone('ok');
    } catch (error) {
      setSaving(false);
      const reason = error instanceof Error && 'status' in error && error.status === 409 ? '配置版本冲突' : '提交失败';
      setMessage(`${reason}。请核对当前配置后重试。`);
      setTone('warn');
    }
  }
  const armed = Boolean(config?.is_armed);
  return (
    <section className="grid gap-4 md:grid-cols-2" aria-label="值守设置">
      <Card>
        <CardHeader>
          <CardTitle>布防状态</CardTitle>
        </CardHeader>
        <CardContent className="space-y-4">
          <div className="flex items-center justify-between gap-3">
            <Badge variant={armed ? 'success' : 'warning'}>{armed ? '已布防' : '已撤防'}</Badge>
            <Button type="button" disabled={!config || saving} onClick={() => update(true)}>
              {armed ? '撤防' : '布防'}
            </Button>
          </div>
          <p className="text-sm text-muted-foreground">
            {config
              ? `连续 ${config.consecutive_frames} 帧触发 · 冷却 ${config.cooldown_sec} 秒`
              : '配置读取失败，正在重试。'}
          </p>
        </CardContent>
      </Card>
      <Card>
        <CardHeader>
          <CardTitle>近距阈值</CardTitle>
        </CardHeader>
        <CardContent>
          <form
            className="space-y-4"
            onSubmit={(event) => {
              event.preventDefault();
              if (editing) update(false);
            }}
          >
            <fieldset className="grid gap-3 sm:grid-cols-2" disabled={!config || saving}>
              <label className="space-y-1.5" htmlFor="enter-threshold">
                <Label htmlFor="enter-threshold">进入</Label>
                <Input
                  id="enter-threshold"
                  type="number"
                  min="0"
                  max="1"
                  step="0.01"
                  required
                  inputMode="decimal"
                  value={enter}
                  onChange={(event) => {
                    setDraft({
                      enter: event.target.value,
                      exit: exit,
                    });
                    setMessage(HINT);
                    setTone('');
                  }}
                />
              </label>
              <label className="space-y-1.5" htmlFor="exit-threshold">
                <Label htmlFor="exit-threshold">退出</Label>
                <Input
                  id="exit-threshold"
                  type="number"
                  min="0"
                  max="1"
                  step="0.01"
                  required
                  inputMode="decimal"
                  value={exit}
                  onChange={(event) => {
                    setDraft({
                      enter: enter,
                      exit: event.target.value,
                    });
                    setMessage(HINT);
                    setTone('');
                  }}
                />
              </label>
            </fieldset>
            <div className="flex items-center gap-3">
              <Button type="submit" disabled={!editing || saving}>
                保存阈值
              </Button>
              <p className={tone === 'ok' ? 'text-sm text-primary' : 'text-sm text-muted-foreground'} role="status">
                {message}
              </p>
            </div>
          </form>
        </CardContent>
      </Card>
    </section>
  );
}
