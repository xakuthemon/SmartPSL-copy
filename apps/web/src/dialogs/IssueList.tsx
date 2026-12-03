import { CircleAlert, Info, TriangleAlert } from 'lucide-react';

export function IssueList({ issues }: { issues: { level: string; message: string }[] }) {
  return (
    <div style={{ marginBottom: 10 }}>
      {issues.map((i, k) => (
        <div key={k} className={`issue ${i.level}`}>
          {i.level === 'error' ? <CircleAlert /> : i.level === 'warning' ? <TriangleAlert /> : <Info />}
          <span>{i.message}</span>
        </div>
      ))}
    </div>
  );
}
