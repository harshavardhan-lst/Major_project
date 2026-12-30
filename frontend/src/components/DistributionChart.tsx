import { Bar, BarChart, CartesianGrid, Cell, ResponsiveContainer, Tooltip, XAxis, YAxis } from 'recharts'

export interface ChartDatum { name: string; count: number; color: string }

export default function DistributionChart({ data }: { data: ChartDatum[] }) {
  return <><div className="chart" role="img" aria-label={data.map((item) => `${item.name}: ${item.count}`).join(', ')}>
    <ResponsiveContainer width="100%" height="100%" minWidth={0}>
      <BarChart data={data} margin={{ top: 12, right: 10, bottom: 0, left: -14 }}>
        <CartesianGrid vertical={false} stroke="#e8edf3" strokeDasharray="4 4" />
        <XAxis dataKey="name" axisLine={false} tickLine={false} tick={{ fill: '#586981', fontSize: 11 }} interval={0} />
        <YAxis allowDecimals={false} axisLine={false} tickLine={false} tick={{ fill: '#586981', fontSize: 11 }} />
        <Tooltip cursor={{ fill: '#f2f5f9' }} labelStyle={{ color: '#14233a' }}
          contentStyle={{ borderRadius: 10, border: '1px solid #dfe6ee' }} formatter={(value) => [value, 'Inspections']} />
        <Bar dataKey="count" radius={[5, 5, 0, 0]} maxBarSize={48} isAnimationActive={false}>
          {data.map((item) => <Cell key={item.name} fill={item.color} />)}
        </Bar>
      </BarChart>
    </ResponsiveContainer>
  </div>
    <p className="muted-note">{data.map(item => item.name + ': ' + item.count).join(' · ')}</p>
    <details><summary>View distribution data</summary>
      <table className="distribution-table"><caption className="sr-only">Inspection distribution</caption>
        <thead><tr><th scope="col">Category</th><th scope="col">Inspections</th></tr></thead>
        <tbody>{data.map(item => <tr key={item.name}><th scope="row">{item.name}</th><td>{item.count}</td></tr>)}</tbody>
      </table>
    </details>
  </>
}
