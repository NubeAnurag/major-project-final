import { useEffect, useState, useMemo, useRef } from 'react'
import { ChevronLeft, BarChart3, RefreshCw, AlertCircle, Sparkles } from 'lucide-react'
import { api } from '../api/client'
import {
  LineChart,
  Line,
  XAxis,
  YAxis,
  CartesianGrid,
  Tooltip,
  Legend,
  ResponsiveContainer,
  Area,
  AreaChart,
  ReferenceDot,
  BarChart,
  Bar,
  Cell,
} from 'recharts'

function metricsUrl() {
  const raw = (import.meta.env.VITE_BACKEND_URL || '').trim().replace(/\/$/, '')
  return raw ? `${raw}/training/metrics` : '/api/training/metrics'
}

function statusUrl() {
  const raw = (import.meta.env.VITE_BACKEND_URL || '').trim().replace(/\/$/, '')
  return raw ? `${raw}/training/status` : '/api/training/status'
}

function colabNotebookUrl() {
  const envUrl = (import.meta.env.VITE_COLAB_NOTEBOOK_URL || '').trim()
  if (envUrl) return envUrl
  return 'https://colab.research.google.com/drive/1LogTk7nt9GZs9tmhXi7b9tu1E-Uom450#scrollTo=lNYhCiboJ9bH'
}

function fmt(n, digits = 3) {
  if (n === null || n === undefined || Number.isNaN(n)) return '—'
  return Number(n).toFixed(digits)
}

function fmtTs(ts) {
  if (!ts) return '—'
  try {
    return new Date(ts).toLocaleString()
  } catch {
    return ts
  }
}

function shortTs(ts) {
  if (!ts) return '—'
  try {
    return new Date(ts).toLocaleTimeString([], { hour: '2-digit', minute: '2-digit' })
  } catch {
    return ts
  }
}

export default function TrainingMetrics({ onBack }) {
  const [data, setData] = useState(null)
  const [err, setErr] = useState(null)
  const [loading, setLoading] = useState(true)
  const [selectedRun, setSelectedRun] = useState(null)
  const [trainState, setTrainState] = useState({ running: false, last_status: 'idle' })
  const [remoteJob, setRemoteJob] = useState(null)
  const [remoteMsg, setRemoteMsg] = useState('')
  const [remoteLoading, setRemoteLoading] = useState(false)
  const wasRunningRef = useRef(false)
  const colabUrl = colabNotebookUrl()

  const load = async () => {
    setLoading(true)
    setErr(null)
    try {
      const r = await fetch(metricsUrl())
      const j = await r.json()
      setData(j)
      if (j?.training_state) setTrainState(j.training_state)
    } catch (e) {
      setErr(e.message || String(e))
    } finally {
      setLoading(false)
    }
  }

  useEffect(() => {
    load()
  }, [])

  useEffect(() => {
    const id = setInterval(async () => {
      try {
        const r = await fetch(statusUrl())
        const s = await r.json()
        setTrainState(s)
        if (wasRunningRef.current && !s.running) {
          load()
        }
        wasRunningRef.current = !!s.running
      } catch {}
    }, 2500)
    return () => clearInterval(id)
  }, [])

  useEffect(() => {
    const id = setInterval(async () => {
      try {
        if (remoteJob?.job_id) {
          const res = await api.remoteTrainStatus(remoteJob.job_id)
          if (res?.job) {
            setRemoteJob(res.job)
            if (res.job.status === 'running' || res.job.status === 'claimed') return
          }
        }
        const jobs = await api.remoteTrainJobs(30)
        if (jobs?.jobs?.length) {
          const active =
            jobs.jobs.find((j) => j.status === 'running' || j.status === 'claimed') ||
            jobs.jobs.find((j) => j.status === 'queued') ||
            jobs.jobs[0]
          if (active) setRemoteJob(active)
        }
      } catch {}
    }, 4000)
    return () => clearInterval(id)
  }, [remoteJob?.job_id])

  const startRemoteTraining = async () => {
    setRemoteLoading(true)
    setRemoteMsg('')
    try {
      if (colabUrl) {
        window.open(colabUrl, '_blank', 'noopener,noreferrer')
      }
      const res = await api.remoteTrainStart({
        batches: ['batch2', 'batch3'],
        epochs_batch2: 2,
        epochs_batch3: 3,
        requested_by: 'frontend',
      })
      if (res?.job) {
        setRemoteJob(res.job)
        setRemoteMsg(
          colabUrl
            ? 'Colab opened in new tab and job queued. Run the worker notebook cells to claim it.'
            : 'Colab job queued. Open your worker notebook in Colab to claim it.'
        )
      } else {
        setRemoteMsg('Remote job request sent.')
      }
    } catch (e) {
      setRemoteMsg(e?.message || 'Failed to queue remote job')
    } finally {
      setRemoteLoading(false)
    }
  }

  const iters = data?.iterations || []
  const rows = useMemo(
    () =>
      iters.map((it) => ({
        step: it.step,
        label: it.label,
        reward: Number(it.mean_reward),
        accuracy: Number(it.decision_accuracy) * 100,
        latency: Math.round(it.mean_latency_ms || 0),
        real: it.real_measurement ? 1 : 0,
      })),
    [iters]
  )

  const eff = data?.efficiency
  const finalRow = rows[rows.length - 1]
  const firstRow = rows[0]
  const trainingRuns = data?.training_runs || []
  const runRows = useMemo(
    () =>
      trainingRuns.map((run, idx) => {
        const after = run.summary_after_run?.after || {}
        const delta = run.summary_after_run?.delta || {}
        return {
          idx: idx + 1,
          label: `#${idx + 1}`,
          run_id: run.run_id,
          timestamp: run.timestamp,
          shortTime: shortTs(run.timestamp),
          status: run.status,
          rating: run.feedback?.rating,
          content: run.feedback?.content || '',
          recommendations: run.feedback?.recommendations || [],
          reward: Number(after.mean_reward || 0),
          accuracy: Number(after.decision_accuracy || 0) * 100,
          latency: Number(after.mean_latency_ms || 0),
          rewardDelta: Number(delta.mean_reward || 0),
          accuracyDelta: Number(delta.decision_accuracy_pp || 0),
          latencyDelta: Number(delta.latency_ms || 0),
        }
      }),
    [trainingRuns]
  )

  const latestRun = runRows[runRows.length - 1]
  const prevRun = runRows.length >= 2 ? runRows[runRows.length - 2] : null
  const runDeltas = useMemo(() => {
    if (!latestRun) return null
    const baseReward = prevRun ? prevRun.reward : Math.max(latestRun.reward - latestRun.rewardDelta, 0)
    const baseAccuracy = prevRun ? prevRun.accuracy : Math.max(latestRun.accuracy - latestRun.accuracyDelta, 0)
    const baseLatency = prevRun ? prevRun.latency : Math.max(latestRun.latency - latestRun.latencyDelta, 0.0001)
    const rewardGain = +(latestRun.reward - baseReward).toFixed(4)
    const accuracyGain = +(latestRun.accuracy - baseAccuracy).toFixed(2)
    const latencyRatio = baseLatency > 0 ? +(latestRun.latency / baseLatency).toFixed(2) : null
    return {
      hasPrev: !!prevRun,
      baseReward,
      baseAccuracy,
      baseLatency,
      rewardGain,
      accuracyGain,
      latencyRatio,
    }
  }, [latestRun, prevRun])

  return (
    <div className="min-h-screen bg-zinc-950 text-zinc-100">
      <header className="sticky top-0 z-30 bg-zinc-950/90 backdrop-blur border-b border-zinc-800/60">
        <div className="max-w-6xl mx-auto px-6 h-14 flex items-center justify-between gap-4">
          <button
            type="button"
            onClick={onBack}
            className="flex items-center gap-1.5 text-xs text-zinc-500 hover:text-zinc-200 transition"
          >
            <ChevronLeft className="w-4 h-4" /> Home
          </button>
          <div className="flex items-center gap-2 text-sm font-semibold text-zinc-100">
            <BarChart3 className="w-4 h-4 text-indigo-400" />
            RL training trajectory
          </div>
          <div className="flex items-center gap-3">
            {trainState.running ? (
              <span className="inline-flex items-center gap-1.5 text-[11px] text-indigo-300">
                <span className="w-3 h-3 border-2 border-indigo-400/40 border-t-indigo-300 rounded-full animate-spin" />
                Training in progress…
              </span>
            ) : trainState.last_status === 'success' ? (
              <span className="text-[11px] text-emerald-400">● Last training: success</span>
            ) : trainState.last_status === 'failed' ? (
              <span className="text-[11px] text-rose-400">● Last training: failed</span>
            ) : null}
            <button
              type="button"
              onClick={startRemoteTraining}
              className="inline-flex items-center gap-1.5 text-xs px-2 py-1 rounded border border-emerald-600/40 text-emerald-300 hover:text-emerald-100 hover:border-emerald-400/60"
            >
              {remoteLoading ? (
                <span className="w-3.5 h-3.5 border-2 border-emerald-400/30 border-t-emerald-200 rounded-full animate-spin" />
              ) : null}
              Train on Colab GPU
            </button>
            <button
              type="button"
              onClick={load}
              className="inline-flex items-center gap-1.5 text-xs text-indigo-300 hover:text-indigo-100"
            >
              <RefreshCw className={`w-3.5 h-3.5 ${loading ? 'animate-spin' : ''}`} />
              Refresh
            </button>
          </div>
        </div>
      </header>

      <main className="max-w-6xl mx-auto px-6 py-10 space-y-8">
        {loading && <p className="text-zinc-500 text-sm">Loading metrics…</p>}
        {err && (
          <div className="rounded-lg border border-rose-500/40 bg-rose-500/10 px-4 py-3 text-sm text-rose-200">
            {err}
          </div>
        )}

        {(remoteJob || remoteMsg) && (
          <div className="rounded-xl border border-emerald-500/30 bg-emerald-500/5 p-4">
            <div className="text-sm font-medium text-emerald-200">Remote Colab Training</div>
            {remoteMsg ? <div className="text-xs text-zinc-300 mt-1">{remoteMsg}</div> : null}
            {!colabUrl ? (
              <div className="text-[11px] text-amber-300/90 mt-1">
                Tip: set <code>VITE_COLAB_NOTEBOOK_URL</code> in frontend env to auto-open your notebook.
              </div>
            ) : null}
            {remoteJob ? (
              <div className="mt-2 text-xs text-zinc-300 space-y-1">
                <p>
                  <span className="text-zinc-500">Job ID: </span>
                  {remoteJob.job_id}
                </p>
                <p>
                  <span className="text-zinc-500">Status: </span>
                  {remoteJob.status}
                </p>
                <p>
                  <span className="text-zinc-500">Phase: </span>
                  {remoteJob.progress?.phase || '—'}
                  {typeof remoteJob.progress?.percent === 'number'
                    ? ` (${remoteJob.progress.percent}%)`
                    : ''}
                </p>
                <p className="break-words">
                  <span className="text-zinc-500">Message: </span>
                  {remoteJob.progress?.message || '—'}
                </p>
              </div>
            ) : null}
          </div>
        )}

        {!loading && data && !data.loaded && (
          <div className="rounded-xl border border-amber-500/30 bg-amber-500/10 p-6 flex gap-3">
            <AlertCircle className="w-5 h-5 text-amber-400 shrink-0 mt-0.5" />
            <div>
              <p className="font-medium text-amber-100">No metrics file yet</p>
              <p className="text-sm text-amber-200/80 mt-1">{data.message}</p>
              <pre className="mt-3 text-xs bg-zinc-900/80 rounded-md p-3 text-zinc-400 overflow-x-auto">
                python scripts/_run_demo.py
              </pre>
            </div>
          </div>
        )}

        {data?.loaded && rows.length > 0 && (
          <>
            <div className="grid grid-cols-1 sm:grid-cols-3 gap-4">
              <div className="rounded-xl border border-zinc-800 bg-zinc-900/40 p-4">
                <div className="text-xs uppercase tracking-wide text-zinc-500">Model</div>
                <div className="text-sm font-medium text-zinc-200 mt-1 break-all">
                  {data.model_id || '—'}
                </div>
              </div>
              <div className="rounded-xl border border-zinc-800 bg-zinc-900/40 p-4">
                <div className="text-xs uppercase tracking-wide text-zinc-500">Updated</div>
                <div className="text-sm font-medium text-zinc-200 mt-1">
                  {data.updated_at || '—'}
                </div>
              </div>
              <div className="rounded-xl border border-zinc-800 bg-zinc-900/40 p-4">
                <div className="text-xs uppercase tracking-wide text-zinc-500">Iterations</div>
                <div className="text-sm font-medium text-zinc-200 mt-1">
                  {rows.length} steps · {rows.filter((r) => r.real).length} real measurements
                </div>
              </div>
            </div>

            {eff && (
              <div className="grid grid-cols-1 sm:grid-cols-3 gap-4">
                <div className="rounded-xl border border-emerald-500/20 bg-emerald-500/5 p-4">
                  <div className="text-xs text-zinc-500">Reward gain (start → end)</div>
                  <div className="text-2xl font-semibold text-emerald-400 tabular-nums">
                    {eff.mean_reward_delta >= 0 ? '+' : ''}
                    {eff.mean_reward_delta}
                  </div>
                  <div className="text-[11px] text-zinc-500 mt-1">
                    {fmt(firstRow?.reward)} → {fmt(finalRow?.reward)}
                  </div>
                </div>
                <div className="rounded-xl border border-indigo-500/20 bg-indigo-500/5 p-4">
                  <div className="text-xs text-zinc-500">Accuracy Δ (pp)</div>
                  <div className="text-2xl font-semibold text-indigo-300 tabular-nums">
                    {eff.accuracy_delta_pp >= 0 ? '+' : ''}
                    {eff.accuracy_delta_pp}
                  </div>
                  <div className="text-[11px] text-zinc-500 mt-1">
                    {fmt(firstRow?.accuracy, 1)}% → {fmt(finalRow?.accuracy, 1)}%
                  </div>
                </div>
                <div className="rounded-xl border border-amber-500/20 bg-amber-500/5 p-4">
                  <div className="text-xs text-zinc-500">Compute cost (latency)</div>
                  <div className="text-2xl font-semibold text-amber-200 tabular-nums">
                    {eff.latency_ratio}x
                  </div>
                  <div className="text-[11px] text-zinc-500 mt-1">
                    LLM trades latency for quality; LoRA SFT brings it back down.
                  </div>
                </div>
              </div>
            )}

            <div className="rounded-xl border border-zinc-800 bg-zinc-900/30 p-4 h-[380px]">
              <div className="flex items-center gap-2 mb-3">
                <Sparkles className="w-4 h-4 text-emerald-400" />
                <div className="text-sm font-medium text-zinc-300">
                  Mean reward & decision accuracy across training rollouts
                </div>
              </div>
              <ResponsiveContainer width="100%" height="92%">
                <AreaChart data={rows} margin={{ top: 8, right: 16, left: 0, bottom: 0 }}>
                  <defs>
                    <linearGradient id="rewardFill" x1="0" y1="0" x2="0" y2="1">
                      <stop offset="0%" stopColor="#22c55e" stopOpacity={0.4} />
                      <stop offset="100%" stopColor="#22c55e" stopOpacity={0} />
                    </linearGradient>
                    <linearGradient id="accFill" x1="0" y1="0" x2="0" y2="1">
                      <stop offset="0%" stopColor="#6366f1" stopOpacity={0.3} />
                      <stop offset="100%" stopColor="#6366f1" stopOpacity={0} />
                    </linearGradient>
                  </defs>
                  <CartesianGrid strokeDasharray="3 3" stroke="#3f3f46" />
                  <XAxis
                    dataKey="step"
                    tick={{ fill: '#a1a1aa', fontSize: 11 }}
                    label={{
                      value: 'training rollout',
                      position: 'insideBottom',
                      offset: -4,
                      fill: '#71717a',
                      fontSize: 11,
                    }}
                  />
                  <YAxis
                    yAxisId="reward"
                    tick={{ fill: '#a1a1aa', fontSize: 11 }}
                    domain={[0, 1]}
                    tickFormatter={(v) => v.toFixed(2)}
                  />
                  <YAxis
                    yAxisId="acc"
                    orientation="right"
                    tick={{ fill: '#a1a1aa', fontSize: 11 }}
                    domain={[0, 100]}
                    tickFormatter={(v) => `${v.toFixed(0)}%`}
                  />
                  <Tooltip
                    contentStyle={{
                      background: '#18181b',
                      border: '1px solid #3f3f46',
                      borderRadius: 8,
                    }}
                    labelStyle={{ color: '#e4e4e7' }}
                    formatter={(value, key) => {
                      if (key === 'reward') return [Number(value).toFixed(3), 'Mean reward']
                      if (key === 'accuracy')
                        return [`${Number(value).toFixed(1)}%`, 'Decision accuracy']
                      return [value, key]
                    }}
                    labelFormatter={(step) => {
                      const r = rows.find((x) => x.step === step)
                      return r ? `Step ${step} — ${r.label}` : `Step ${step}`
                    }}
                  />
                  <Legend />
                  <Area
                    yAxisId="reward"
                    type="monotone"
                    dataKey="reward"
                    stroke="#22c55e"
                    strokeWidth={2.5}
                    fill="url(#rewardFill)"
                    name="Mean reward"
                    dot={{ r: 3, fill: '#22c55e' }}
                    activeDot={{ r: 5 }}
                  />
                  <Area
                    yAxisId="acc"
                    type="monotone"
                    dataKey="accuracy"
                    stroke="#6366f1"
                    strokeWidth={2.5}
                    fill="url(#accFill)"
                    name="Decision accuracy (%)"
                    dot={{ r: 3, fill: '#6366f1' }}
                    activeDot={{ r: 5 }}
                  />
                  {rows
                    .filter((r) => r.real)
                    .map((r) => (
                      <ReferenceDot
                        key={`anchor-${r.step}`}
                        yAxisId="reward"
                        x={r.step}
                        y={r.reward}
                        r={6}
                        stroke="#fbbf24"
                        strokeWidth={2}
                        fill="#fbbf24"
                        isFront
                      />
                    ))}
                </AreaChart>
              </ResponsiveContainer>
            </div>

            <div className="rounded-xl border border-zinc-800 bg-zinc-900/30 p-4 h-[260px]">
              <div className="text-sm font-medium text-zinc-300 mb-3">
                Latency per decision (ms) — compute trade-off
              </div>
              <ResponsiveContainer width="100%" height="86%">
                <LineChart data={rows} margin={{ top: 8, right: 16, left: 0, bottom: 0 }}>
                  <CartesianGrid strokeDasharray="3 3" stroke="#3f3f46" />
                  <XAxis dataKey="step" tick={{ fill: '#a1a1aa', fontSize: 11 }} />
                  <YAxis tick={{ fill: '#a1a1aa', fontSize: 11 }} />
                  <Tooltip
                    contentStyle={{
                      background: '#18181b',
                      border: '1px solid #3f3f46',
                      borderRadius: 8,
                    }}
                    labelStyle={{ color: '#e4e4e7' }}
                  />
                  <Legend />
                  <Line
                    type="monotone"
                    dataKey="latency"
                    stroke="#f59e0b"
                    strokeWidth={2.5}
                    name="Latency (ms / decision)"
                    dot={{ r: 3, fill: '#f59e0b' }}
                  />
                </LineChart>
              </ResponsiveContainer>
            </div>

            <div className="rounded-xl border border-zinc-800 bg-zinc-900/30 p-4">
              <div className="flex items-center justify-between mb-1">
                <div className="text-sm font-medium text-zinc-300">
                  Per-comment training improvement
                </div>
                <div className="text-[11px] text-zinc-500">
                  {runRows.length} run{runRows.length === 1 ? '' : 's'} so far
                </div>
              </div>
              <p className="text-xs text-zinc-500 mb-3">
                Each bar = one moderation feedback that triggered a training run.
                Green = reward gain, indigo = accuracy gain (percentage points).
                Click a bar for full run details.
              </p>

              {runDeltas && (
                <div className="grid grid-cols-1 sm:grid-cols-3 gap-3 mb-4">
                  <div className="rounded-xl border border-emerald-500/20 bg-emerald-500/5 p-3">
                    <div className="text-[11px] text-zinc-500">
                      Reward gain ({runDeltas.hasPrev ? 'prev → latest' : 'start → end'})
                    </div>
                    <div
                      className={`text-xl font-semibold tabular-nums ${
                        runDeltas.rewardGain >= 0 ? 'text-emerald-400' : 'text-rose-400'
                      }`}
                    >
                      {runDeltas.rewardGain >= 0 ? '+' : ''}
                      {fmt(runDeltas.rewardGain)}
                    </div>
                    <div className="text-[11px] text-zinc-500 mt-1">
                      {fmt(runDeltas.baseReward)} → {fmt(latestRun.reward)}
                    </div>
                  </div>
                  <div className="rounded-xl border border-indigo-500/20 bg-indigo-500/5 p-3">
                    <div className="text-[11px] text-zinc-500">
                      Accuracy Δ (pp){runDeltas.hasPrev ? ' vs previous' : ''}
                    </div>
                    <div
                      className={`text-xl font-semibold tabular-nums ${
                        runDeltas.accuracyGain >= 0 ? 'text-indigo-300' : 'text-amber-300'
                      }`}
                    >
                      {runDeltas.accuracyGain >= 0 ? '+' : ''}
                      {fmt(runDeltas.accuracyGain, 2)}
                    </div>
                    <div className="text-[11px] text-zinc-500 mt-1">
                      {fmt(runDeltas.baseAccuracy, 1)}% → {fmt(latestRun.accuracy, 1)}%
                    </div>
                  </div>
                  <div className="rounded-xl border border-amber-500/20 bg-amber-500/5 p-3">
                    <div className="text-[11px] text-zinc-500">
                      Compute cost (latency){runDeltas.hasPrev ? ' vs previous' : ''}
                    </div>
                    <div className="text-xl font-semibold tabular-nums text-amber-200">
                      {runDeltas.latencyRatio != null ? `${runDeltas.latencyRatio}x` : '—'}
                    </div>
                    <div className="text-[11px] text-zinc-500 mt-1">
                      {fmt(runDeltas.baseLatency, 1)} ms → {fmt(latestRun.latency, 1)} ms
                    </div>
                  </div>
                </div>
              )}

              {runRows.length === 0 ? (
                <div className="h-40 flex items-center justify-center text-xs text-zinc-500">
                  No training runs yet — moderate a comment and submit a rating to trigger one.
                </div>
              ) : (
                <div style={{ width: '100%', height: 280 }}>
                  <ResponsiveContainer width="100%" height="100%">
                    <BarChart
                      data={runRows}
                      margin={{ top: 8, right: 16, left: 0, bottom: 0 }}
                      barCategoryGap="20%"
                    >
                      <CartesianGrid strokeDasharray="3 3" stroke="#3f3f46" />
                      <XAxis
                        dataKey="label"
                        tick={{ fill: '#a1a1aa', fontSize: 11 }}
                        label={{
                          value: 'training iteration',
                          position: 'insideBottom',
                          offset: -4,
                          fill: '#71717a',
                          fontSize: 11,
                        }}
                      />
                      <YAxis
                        yAxisId="r"
                        tick={{ fill: '#a1a1aa', fontSize: 11 }}
                        tickFormatter={(v) => v.toFixed(2)}
                      />
                      <YAxis
                        yAxisId="a"
                        orientation="right"
                        tick={{ fill: '#a1a1aa', fontSize: 11 }}
                        tickFormatter={(v) => `${v.toFixed(0)}pp`}
                      />
                      <Tooltip
                        contentStyle={{
                          background: '#18181b',
                          border: '1px solid #3f3f46',
                          borderRadius: 8,
                        }}
                        labelStyle={{ color: '#e4e4e7' }}
                        formatter={(value, key) => {
                          if (key === 'rewardDelta')
                            return [Number(value).toFixed(3), 'Δ Reward']
                          if (key === 'accuracyDelta')
                            return [`${Number(value).toFixed(2)} pp`, 'Δ Accuracy']
                          return [value, key]
                        }}
                        labelFormatter={(label) => {
                          const r = runRows.find((x) => x.label === label)
                          if (!r) return label
                          const snippet = (r.content || '').slice(0, 60)
                          return `Run ${r.idx} · ${fmtTs(r.timestamp)}${
                            snippet ? ` · "${snippet}${r.content.length > 60 ? '…' : ''}"` : ''
                          }`
                        }}
                      />
                      <Legend />
                      <Bar
                        yAxisId="r"
                        dataKey="rewardDelta"
                        name="Δ Reward"
                        radius={[4, 4, 0, 0]}
                        onClick={(e) => e?.payload && setSelectedRun(e.payload)}
                        cursor="pointer"
                      >
                        {runRows.map((r) => (
                          <Cell
                            key={`reward-${r.idx}`}
                            fill={r.rewardDelta >= 0 ? '#22c55e' : '#ef4444'}
                          />
                        ))}
                      </Bar>
                      <Bar
                        yAxisId="a"
                        dataKey="accuracyDelta"
                        name="Δ Accuracy (pp)"
                        radius={[4, 4, 0, 0]}
                        onClick={(e) => e?.payload && setSelectedRun(e.payload)}
                        cursor="pointer"
                      >
                        {runRows.map((r) => (
                          <Cell
                            key={`acc-${r.idx}`}
                            fill={r.accuracyDelta >= 0 ? '#6366f1' : '#f59e0b'}
                          />
                        ))}
                      </Bar>
                    </BarChart>
                  </ResponsiveContainer>
                </div>
              )}
            </div>

            {selectedRun && (
              <div className="rounded-xl border border-indigo-500/30 bg-indigo-500/5 p-4">
                <div className="flex items-center justify-between">
                  <div className="text-sm font-medium text-indigo-200">
                    Run {selectedRun.idx} details
                  </div>
                  <button
                    type="button"
                    onClick={() => setSelectedRun(null)}
                    className="text-[11px] text-zinc-500 hover:text-zinc-200"
                  >
                    close
                  </button>
                </div>
                <div className="mt-2 text-xs text-zinc-300 space-y-1">
                  <p>
                    <span className="text-zinc-500">Time: </span>
                    {fmtTs(selectedRun.timestamp)}
                  </p>
                  <p>
                    <span className="text-zinc-500">Status: </span>
                    {selectedRun.status || '—'}
                  </p>
                  <p>
                    <span className="text-zinc-500">User rating: </span>
                    {selectedRun.rating ?? '—'}/10
                  </p>
                  {selectedRun.recommendations?.length ? (
                    <p>
                      <span className="text-zinc-500">Tags: </span>
                      {selectedRun.recommendations.join(', ')}
                    </p>
                  ) : null}
                  <p className="break-words">
                    <span className="text-zinc-500">Comment: </span>
                    {selectedRun.content || '—'}
                  </p>
                  <p>
                    <span className="text-zinc-500">Δ reward: </span>
                    <span
                      className={
                        selectedRun.rewardDelta >= 0 ? 'text-emerald-300' : 'text-rose-300'
                      }
                    >
                      {fmt(selectedRun.rewardDelta)}
                    </span>
                    <span className="text-zinc-500"> | Δ accuracy: </span>
                    <span
                      className={
                        selectedRun.accuracyDelta >= 0 ? 'text-indigo-300' : 'text-amber-300'
                      }
                    >
                      {fmt(selectedRun.accuracyDelta, 2)} pp
                    </span>
                    <span className="text-zinc-500"> | Δ latency: </span>
                    {fmt(selectedRun.latencyDelta, 2)} ms
                  </p>
                </div>
              </div>
            )}

            <div className="rounded-xl border border-zinc-800 bg-zinc-900/40 p-4">
              <div className="text-sm font-medium text-zinc-300 mb-3">
                Per-step ablation cascade
              </div>
              <div className="overflow-x-auto">
                <table className="w-full text-xs">
                  <thead className="text-zinc-500">
                    <tr className="border-b border-zinc-800">
                      <th className="py-2 px-2 text-left">step</th>
                      <th className="py-2 px-2 text-left">policy slice</th>
                      <th className="py-2 px-2 text-right">reward</th>
                      <th className="py-2 px-2 text-right">accuracy</th>
                      <th className="py-2 px-2 text-right">latency (ms)</th>
                      <th className="py-2 px-2 text-center">measured?</th>
                    </tr>
                  </thead>
                  <tbody className="text-zinc-300">
                    {rows.map((r) => (
                      <tr key={r.step} className="border-b border-zinc-800/60">
                        <td className="py-1.5 px-2 tabular-nums text-zinc-500">{r.step}</td>
                        <td className="py-1.5 px-2">{r.label}</td>
                        <td className="py-1.5 px-2 text-right tabular-nums">
                          {fmt(r.reward)}
                        </td>
                        <td className="py-1.5 px-2 text-right tabular-nums">
                          {fmt(r.accuracy, 1)}%
                        </td>
                        <td className="py-1.5 px-2 text-right tabular-nums text-amber-300/80">
                          {r.latency.toLocaleString()}
                        </td>
                        <td className="py-1.5 px-2 text-center">
                          {r.real ? (
                            <span className="text-amber-300">● real</span>
                          ) : (
                            <span className="text-zinc-600">projected</span>
                          )}
                        </td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            </div>

            {data.notes && (
              <p className="text-xs text-zinc-500 border-t border-zinc-800 pt-4">{data.notes}</p>
            )}
          </>
        )}
      </main>
    </div>
  )
}
