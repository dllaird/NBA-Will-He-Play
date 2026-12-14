// Building blocks of the board: headshots, status tags, the play-probability meter, and the game card.
import { useState } from "react"
import { cn } from "@/lib/utils"
import { Tooltip, TooltipContent, TooltipTrigger } from "@/components/ui/tooltip"
import type { Game, Player, Status, Team } from "@/types"

const HEADSHOT = (id: number) => `https://cdn.nba.com/headshots/nba/latest/260x190/${id}.png`
const HEADSHOT_FALLBACK = "https://cdn.nba.com/headshots/nba/latest/260x190/fallback.png"
export const LOGO = (id: number) => `https://cdn.nba.com/logos/nba/${id}/global/L/logo.svg`

const SHORT: Record<Status, string> = {
  Questionable: "Q", Doubtful: "D", Out: "OUT", Probable: "P", Available: "AVAIL", Cleared: "CLEARED",
}
const STATUS_STYLE: Record<Status, string> = {
  Questionable: "text-p-mid bg-p-mid/10",
  Doubtful: "text-p-low bg-p-low/10",
  Out: "text-p-min bg-p-min/10",
  Probable: "text-p-high bg-p-high/10",
  Available: "text-p-high bg-p-high/10",
  Cleared: "text-p-high bg-p-high/10",
}

export type Tone = "none" | "high" | "mid" | "low" | "min"
export const tone = (p: number | null): Tone =>
  p == null ? "none" : p >= 0.7 ? "high" : p >= 0.35 ? "mid" : p >= 0.08 ? "low" : "min"
export const TONE_TEXT: Record<Tone, string> = {
  none: "text-muted-foreground", high: "text-p-high", mid: "text-p-mid", low: "text-p-low", min: "text-p-min",
}
const TONE_BG: Record<Tone, string> = {
  none: "bg-muted-foreground", high: "bg-p-high", mid: "bg-p-mid", low: "bg-p-low", min: "bg-p-min",
}
export const pct = (p: number | null) =>
  p == null ? "" : p < 0.01 ? "<1%" : p > 0.99 ? ">99%" : `${Math.round(p * 100)}%`

export function Headshot({ id, className }: { id: number; className?: string }) {
  const [src, setSrc] = useState(HEADSHOT(id))
  return (
    <div className={cn("size-9 shrink-0 overflow-hidden rounded-md border border-border bg-muted", className)}>
      <img src={src} alt="" loading="lazy" onError={() => src !== HEADSHOT_FALLBACK && setSrc(HEADSHOT_FALLBACK)}
        className="size-full scale-125 translate-y-[6%] object-cover object-top" />
    </div>
  )
}

export function StatusTag({ status, path }: { status: Status; path?: Status[] }) {
  const trail = path && path.length > 1 ? path.slice(0, -1).map(s => SHORT[s] ?? s).join(" → ") + " → " : ""
  return (
    <span title={(path ?? [status]).join(" → ")}
      className={cn("inline-flex items-center rounded px-1.5 text-[11px] font-semibold leading-5", STATUS_STYLE[status])}>
      {trail && <span className="font-normal opacity-60">{trail}</span>}{SHORT[status] ?? status}
    </span>
  )
}

export function Why({ text }: { text: string | null }) {
  if (!text) return null
  return (
    <Tooltip>
      <TooltipTrigger asChild>
        <button type="button" aria-label={"Why: " + text}
          className="inline-flex size-4 shrink-0 items-center justify-center rounded text-[10px] text-muted-foreground ring-1 ring-border hover:text-foreground hover:ring-muted-foreground focus-visible:text-foreground focus-visible:ring-accent outline-none cursor-help">
          ?
        </button>
      </TooltipTrigger>
      <TooltipContent side="left" className="max-w-80 rounded-md border border-border bg-popover px-3 py-2 font-mono text-xs leading-relaxed text-popover-foreground shadow-lg">
        <div className="mb-1 text-[11px] text-muted-foreground">Why</div>
        {text}
      </TooltipContent>
    </Tooltip>
  )
}

/** Percentage over a thin progress bar. */
export function Meter({ p, why }: { p: number; why: string | null }) {
  const t = tone(p)
  return (
    <div role="meter" aria-valuemin={0} aria-valuemax={100} aria-valuenow={Math.round(p * 100)} aria-label="Chance to play" className="w-full">
      <div className={cn("flex items-center justify-end gap-1.5 text-lg font-semibold tabular-nums leading-none", TONE_TEXT[t])}>
        {pct(p)}<Why text={why} />
      </div>
      <div className="mt-2 h-1 w-full overflow-hidden rounded-full bg-muted">
        <div className={cn("h-full rounded-full transition-[width] duration-500", TONE_BG[t])} style={{ width: `${Math.max(2, p * 100)}%` }} />
      </div>
    </div>
  )
}

export function Result({ result, minutes }: { result: Player["result"]; minutes: number | null }) {
  if (!result) return null
  return result === "played"
    ? <span className="rounded px-1.5 text-[11px] leading-5 text-p-high ring-1 ring-p-high/30">played {Math.round(minutes ?? 0)} min</span>
    : <span className="rounded px-1.5 text-[11px] leading-5 text-muted-foreground ring-1 ring-border">dnp</span>
}

function PlayerRow({ pl }: { pl: Player }) {
  return (
    <li className={cn("grid grid-cols-[36px_minmax(0,1fr)_auto] items-center gap-3 px-4 py-2.5 hover:bg-muted/50", (pl.upgraded || pl.downgraded) && "opacity-50")}>
      <Headshot id={pl.person_id} />
      <div className="min-w-0">
        <div className="flex items-center gap-2">
          <span className="truncate font-semibold text-foreground">{pl.name}</span>
          <StatusTag status={pl.status} path={pl.path} />
          <Result result={pl.result} minutes={pl.minutes} />
        </div>
        <div className="truncate text-xs text-muted-foreground">{pl.reason || "no reason given"}</div>
      </div>
      <div className="w-20 text-right sm:w-24">
        {pl.upgraded || pl.downgraded || pl.p_play == null
          ? <div className="text-xs text-muted-foreground">{pl.downgraded ? "ruled out" : pl.status === "Cleared" ? "off report" : "upgraded"}</div>
          : <Meter p={pl.p_play} why={pl.why} />}
      </div>
    </li>
  )
}

function TeamColumn({ team }: { team: Team }) {
  if (!team.players.length) return <section className="hidden md:block" />
  return (
    <section className="min-w-0 py-1">
      <div className="flex items-center gap-2 px-4 pb-1 pt-2 text-[11px] text-muted-foreground">
        <img src={LOGO(team.team_id)} alt="" className="size-4" />
        <span className="text-purple">{team.code.toLowerCase()}</span>
        <span>· {team.players.length} listed</span>
      </div>
      <ul>{team.players.map(pl => <PlayerRow key={pl.person_id} pl={pl} />)}</ul>
    </section>
  )
}

function TeamHead({ team, align }: { team: Team; align: "left" | "right" }) {
  return (
    <div className={cn("flex min-w-0 items-center gap-2.5", align === "right" && "flex-row-reverse text-right")}>
      <img src={LOGO(team.team_id)} alt="" className="size-7 shrink-0" />
      <div className="min-w-0 truncate">
        <span className="font-semibold">{team.name}</span>
        <span className="ml-2 text-xs text-muted-foreground max-sm:hidden">{team.code}</span>
      </div>
      {team.score != null && <span className="text-lg font-semibold tabular-nums">{team.score}</span>}
    </div>
  )
}

export function GameCard({ game }: { game: Game }) {
  const [away, home] = game.teams
  const live = game.state === "live", final = game.state === "final"
  const hasPlayers = away.players.length > 0 || home.players.length > 0
  return (
    <article className="overflow-hidden rounded-lg border border-border bg-card">
      <header className="grid grid-cols-[minmax(0,1fr)_auto_minmax(0,1fr)] items-center gap-3 border-b border-border px-4 py-3">
        <TeamHead team={away} align="left" />
        <div className="flex flex-col items-center text-[11px] leading-tight">
          <span className="text-muted-foreground">@</span>
          <span className={cn("flex items-center gap-1.5 whitespace-nowrap",
            live ? "text-p-min" : final ? "text-muted-foreground" : "text-accent")}>
            {live && <i className="size-1.5 animate-pulse rounded-full bg-p-min" />}
            {final ? "final" : live ? game.status_text || "live" : game.tip_et}
          </span>
        </div>
        <TeamHead team={home} align="right" />
      </header>
      {hasPlayers
        ? <div className="grid grid-cols-1 divide-border md:grid-cols-2 md:divide-x max-md:divide-y">
            <TeamColumn team={away} /><TeamColumn team={home} />
          </div>
        : <div className="px-4 py-2 text-xs text-muted-foreground">no players on the report</div>}
    </article>
  )
}
