import type { Alarm } from '@/api';
import { formatTime, levels, levelVariants, poses } from '@/api';
import { Badge } from '@/components/ui/badge';
import { Button } from '@/components/ui/button';
import { Select, SelectContent, SelectItem, SelectTrigger, SelectValue } from '@/components/ui/select';
import { Table, TableBody, TableCell, TableHead, TableHeader, TableRow } from '@/components/ui/table';

export function AlarmHistory({
  alarms,
  total,
  page,
  pageSize,
  level,
  loading,
  message,
  pending,
  onLevel,
  onPage,
  onAck,
}: {
  alarms: Alarm[];
  total: number;
  page: number;
  pageSize: number;
  level: string;
  loading: boolean;
  message: string;
  pending: Set<number>;
  onLevel: (level: string) => void;
  onPage: (page: number) => void;
  onAck: (id: number) => void;
}) {
  const pages = Math.ceil(total / pageSize);
  return (
    <section aria-labelledby="history-title" className="space-y-4">
      <div className="flex flex-wrap items-center justify-between gap-3">
        <h2 id="history-title" className="text-lg font-semibold">
          告警记录 <span className="text-sm font-normal text-muted-foreground">共 {total} 条</span>
        </h2>
        <div className="flex items-center gap-2">
          <span className="text-sm text-muted-foreground">级别</span>
          <Select value={level || 'all'} onValueChange={(value) => onLevel(value === 'all' ? '' : value)}>
            <SelectTrigger className="w-36">
              <SelectValue />
            </SelectTrigger>
            <SelectContent>
              <SelectItem value="all">全部级别</SelectItem>
              <SelectItem value="HIGH">高危</SelectItem>
              <SelectItem value="WARN">预警</SelectItem>
            </SelectContent>
          </Select>
        </div>
      </div>
      {message && <p className="text-sm text-muted-foreground">{message}</p>}
      <Table aria-labelledby="history-title">
        <TableHeader>
          <TableRow>
            <TableHead>时间（本地）</TableHead>
            <TableHead>设备</TableHead>
            <TableHead>级别</TableHead>
            <TableHead>姿态</TableHead>
            <TableHead>相对深度</TableHead>
            <TableHead>处理状态</TableHead>
          </TableRow>
        </TableHeader>
        <TableBody>
          {alarms.map((item) => (
            <TableRow key={item.id}>
              <TableCell>{formatTime(item.timestamp)}</TableCell>
              <TableCell>{item.device_id}</TableCell>
              <TableCell>
                <Badge variant={levelVariants[item.alarm_level] ?? 'secondary'}>
                  {levels[item.alarm_level] ?? item.alarm_level}
                </Badge>
              </TableCell>
              <TableCell>{poses[item.pose_label] ?? item.pose_label}</TableCell>
              <TableCell>
                {item.depth_score == null ? '—' : `${item.depth_score.toFixed(2)}${item.is_near ? ' · 近距' : ''}`}
              </TableCell>
              <TableCell>
                {item.handled ? (
                  '已确认'
                ) : (
                  <Button
                    size="sm"
                    variant="outline"
                    disabled={pending.has(item.id)}
                    aria-label={`确认告警 #${item.id}`}
                    onClick={() => onAck(item.id)}
                  >
                    确认告警
                  </Button>
                )}
              </TableCell>
            </TableRow>
          ))}
        </TableBody>
      </Table>
      {!alarms.length && (
        <p className="py-10 text-center text-sm text-muted-foreground" role="status">
          {loading ? '正在读取告警记录…' : level ? '暂无符合所选级别的告警' : '暂无告警记录'}
        </p>
      )}
      <nav className="flex items-center justify-center gap-4" aria-label="告警分页">
        <Button type="button" variant="outline" size="sm" disabled={page <= 1} onClick={() => onPage(page - 1)}>
          上一页
        </Button>
        <span className="text-sm text-muted-foreground" aria-live="polite">
          {pages ? `${page} / ${pages}` : '—'}
        </span>
        <Button type="button" variant="outline" size="sm" disabled={page >= pages} onClick={() => onPage(page + 1)}>
          下一页
        </Button>
      </nav>
    </section>
  );
}
