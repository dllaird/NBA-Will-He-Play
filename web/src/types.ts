// Shape of GET /api/board (written by willheplay/live.py).
export type Status = "Questionable" | "Doubtful" | "Out" | "Probable" | "Available" | "Cleared"

export interface Player {
  person_id: number
  name: string
  status: Status
  path: Status[]
  upgraded: boolean
  reason: string | null
  p_play: number | null
  why: string | null
  result: "played" | "dnp" | null
  minutes: number | null
}

export interface Team {
  side: "away" | "home"
  code: string
  team_id: number
  name: string
  score: number | null
  players: Player[]
}

export interface Game {
  game_id: string
  tip_utc: string
  tip_et: string
  state: "scheduled" | "live" | "final"
  status_text: string
  teams: [Team, Team]
}

export interface BoardResponse {
  today: string
  board: { date: string; latest_report_et?: string; updated_et?: string; games: Game[] }
  status: { running?: boolean; ok?: boolean; finished?: string; error?: string }
}
