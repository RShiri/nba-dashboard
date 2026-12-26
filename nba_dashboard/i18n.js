/* English / Hebrew strings for the static dashboard. {name}-style placeholders are filled by t(). */
const I18N = {
  en: {
    skip: "Skip to content",
    brand_a: "Israeli NBA",
    brand_b: "Analytics",
    style: "Style",
    player: "Player",
    page: "Page",
    source: "View source on GitHub",
    loading: "Loading…",
    load_error: "The dashboard data could not be loaded. Refresh the page to try again.",
    data_updated: "Last daily run",
    games_tracked: "{name} games this season",

    page_dashboard: "Dashboard",
    page_career: "Career Analysis",
    page_league: "League Trends",
    page_raw: "Raw Data",
    page_shots: "Shot Maps",
    page_deepdive: "Research: Deep Dive",
    page_project: "About the Project",
    page_about: "About Me",

    // dashboard
    hero_sub: "360° performance analytics · {season} season",
    intro_dashboard: "Season at a glance for {name}: per-game averages with the change against last season, then every game of the last three seasons. Bars are points (accent colour for a win, red for a loss), the line is minutes played.",
    no_games_yet: "{name} hasn't logged an NBA game yet. Check back once the season tips off.",
    no_games_season: "{name} hasn't played a game in the {season} season yet, so the season cards will appear after the first box score. The charts below cover earlier seasons.",
    rank_drives: "<b>{n} in the NBA in drives per game</b> in {season} ({v} a game).",
    rank_ft: "<b>{n} in free throws made</b> in {season} ({v}).",

    // pace
    pace_title: "This season against last, at the same point",
    pace_pick: "Stat to compare",
    pace_btn_PTS: "Points", pace_btn_REB: "Rebounds", pace_btn_AST: "Assists",
    pace_PTS: "points", pace_REB: "rebounds", pace_AST: "assists",
    pace_text: "After {n} games: <b>{now}</b> {stat} a game, against <b>{then}</b> at the same point of {prev}. He finished that season on {full}.",
    pace_no_prev: "After {n} games: <b>{now}</b> {stat} a game. He played {m} games in {prev}, so there is no same point to compare with.",
    pace_note: "Each line is the average so far after that many games. The early part of a line jumps because one game weighs a lot. The dashed line marks today.",
    pace_x: "Games played", pace_y: "Average so far", pace_game: "Game",

    // freshness
    last_game: "Latest game",
    fresh_title: "How fresh is each number",
    fresh_games: "Game logs", fresh_shots: "Shot locations", fresh_adv: "Usage rate, net rating", fresh_race: "All-Stars and free throw leaders", fresh_trends: "League trends",
    fresh_games_v: "{n} games, latest {d}", fresh_shots_v: "{n} of {all} shots have a location", fresh_season: "Season {season}", fresh_none: "None yet",
    fresh_ok: "This season", fresh_old: "Last available",
    fresh_late: "The daily refresh has not run for {n} days.",
    fresh_note: "stats.nba.com stopped answering automated requests in October 2026. Since then this season's games and shots come from ESPN's public feeds. The rest keeps its last good table, with its season written next to it.",
    kpi_pts: "Points / G", kpi_reb: "Rebounds / G", kpi_ast: "Assists / G", kpi_min: "Minutes / G",
    kpi_fg: "Field goal %", kpi_3p: "3-point %", kpi_ft: "Free throw %", kpi_gp: "Games played",
    kpi_caption: "▲▼ deltas compare the current season to the prior full season (per-game rates; shooting in percentage points).",
    impact: "{season} impact",
    points: "Points", minutes: "Minutes", pts_win: "PTS (win)", pts_loss: "PTS (loss)", avg_min: "Avg MIN ({v})", avg_pts: "Avg PTS: {v}",

    // career
    career_title: "{name} — Career Trajectory Analysis",
    intro_career: "How {name}'s game has grown season by season. Per-game numbers show raw output; per-36 numbers remove the effect of minutes, so a bench year and a starter year can be compared fairly. Usage and true shooting show how big the role is and how efficiently he scores in it.",
    no_career: "Not enough career data yet to chart a trajectory.",
    per_game: "Per game stats", per36: "Per 36 minutes",
    usage: "Usage rate", usage_note: "Share of team plays used by the player while on the floor. High (>30%): primary scorers such as Luka or Giannis. Low (<15%): role players.",
    usage_axis: "Usage %", league_avg_usg: "League avg (20%)",
    ts: "True shooting %", ts_note: "Scoring efficiency that counts a three as 1.5 shots' worth and includes free throws. Elite (>60%): Curry, Jokić. Average about 58%. Poor below 52%.",
    ts_axis: "TS %", league_avg_ts: "League avg (58%)", season: "Season",

    // league
    league_title: "League Trends & Advanced Metrics",
    intro_league: "League-wide context that isn't about one player: how much each team leans on its star, and who leads the NBA in creating threes, drawing fouls and attacking the rim.",
    helio_title: "1. Heliocentric offenses: team vs. star output",
    helio_note: "How much of a team's total offense comes from its biggest star? (points + created points)",
    helio_chart: "Offensive dependence (sorted by team offense)",
    team_ppg: "Team avg PPG", star_output: "Star player total output", points_prod: "Points production",
    league_old: "These tables are from the {season} season. The NBA's tracking feed has not answered since October 2026, so this season's tables are not here yet.",
    league_live: "Tables from the {season} season so far.",
    no_league: "League trend data isn't in the current data snapshot yet. It fills in after the next daily refresh that reaches the NBA tracking endpoints.",
    leaderboards: "2. Specialized leaderboards",
    snipers: "Sniper finders", snipers_note: "Best at creating 3-point looks.",
    magnets: "Foul magnets", magnets_note: "Most fouls drawn (PFD).",
    rim: "Rim pressure", rim_note: "Most drives per game.",
    no_data: "No data",
    col_rank: "#", col_player: "Player", col_team: "Team", col_ast3: "Assists to 3P", col_ast: "Total AST",
    col_pfd: "Fouls drawn", col_drives: "Drives/G", col_drive_pts: "Drive PTS",

    // raw
    raw_title: "{name} — Raw Data & Custom Trends",
    intro_raw: "Every column the NBA stats API returns for {name}'s career, plus the advanced numbers merged in. Pick any metrics to plot them together over time (hold Ctrl or ⌘ to select several), or read the table below.",
    no_raw: "No career data yet.",
    trend_viewer: "Interactive trend viewer", select_metrics: "Select metrics", custom_trends: "Custom trends",
    career_table: "Career data table",

    // shots
    shots_title: "{name} — Shot Analysis",
    intro_shots: "{name}'s field-goal attempts, plotted where it happened on a half court. Switch to the 12-zone view to see shooting percentage by area (blue below 35%, yellow 35–45%, red 45% and up), or turn on compare mode to put two seasons side by side.",
    no_shots: "No shot chart data available yet for {name}.",
    compare_mode: "Compare mode", season_a: "Season A", season_b: "Season B", map_style: "Map style",
    shot_chart: "Shot chart", zone_eff: "12-zone efficiency", made: "Made", missed: "Missed",
    shot_title: "{season} shot chart", zone_title: "{season} zone efficiency", no_data_title: "{season} - no data",
    download_png: "Download PNG",

    // deep dive
    deep_title: "{name} — All-Star Comparison",
    intro_deep: "A research lab that measures {name}'s current season against real All-Stars. The Benchmark tab uses the final 2024-25 numbers of that season's All-Stars, a fixed bar that never moves. The Race tab uses the latest numbers we have for the same players, with the season written on the tab.",
    scouting_summary: "Read: what the numbers say about {name}",
    ft_title: "{season} season: free throw leaders (top 10)",
    sort_by: "Sort leaderboard by", ft_att: "Total attempts", ft_made: "Total made", ft_pct: "FT%",
    col_games: "Games", col_made: "Total made", col_att: "Total attempts",
    no_games_deep: "{name} hasn't played an NBA game yet this season, so the All-Star comparison lab activates once box scores are logged.",
    tab_bench: "Benchmark ({season} All-Stars)", tab_race: "The Race ({season} All-Star stats)",
    no_allstar: "No {season} All-Star data found yet.",
    comparing_bench: "Comparing {name}'s <b>current</b> stats against the <b>final</b> stats of the {season} All-Stars.",
    comparing_race: "Comparing {name}'s <b>current</b> stats against the <b>current ({season})</b> stats of the same All-Star cohort.",
    comparing_race_old: "Comparing {name}'s <b>current</b> stats against the <b>{season}</b> stats of the same All-Stars. The NBA's stats service has not answered since October 2026, so their numbers for this season are not here yet.",
    s_thresh_bench: "1. The All-Star threshold", s_thresh_race: "1. The race threshold",
    s_triple: "2. The triple threat", s_triple_race: "2. The triple threat ({season})",
    s_sep: "3. Separation chart (usage vs efficiency)", s_sep_race: "3. Separation chart ({season} performance)",
    s_table: "4. Full league comparison table", s_table_race: "4. {season} leaderboard",
    s_cases: "5. Advanced case studies", s_cases_race: "5. Advanced case studies ({season})",
    s_whatif: "6. What-if: Deni vs Luka efficiency", whatif_note: "How would Deni compare if he had Luka Dončić's usage rate (37.9%)? Both players' numbers here are fixed, from early in the 2025-26 season.",
    thresh_chart: "The All-Star threshold", per_game_axis: "Per game", allstar_avg: "All-Star avg", entry: "{name} (entry)",
    verdict: "The analytical verdict", pct_scoring: "Scoring percentile", pct_reb: "Rebounding percentile", pct_play: "Playmaking percentile",
    verdict_note: "Compares {first} against the selected All-Star roster. Being in the {p} percentile for scoring means he scores more than {n}% of the group.",
    v_star: "<b>All-Star caliber</b>: {first} ranks in the top half of this group ({p} percentile avg).",
    v_border: "<b>Borderline</b>: {first} is competitive with lower-tier All-Stars ({p} percentile avg).",
    v_dev: "<b>Developing</b>: {first} shows flashes but trails the All-Star pack ({p} percentile avg).",
    triple_chart: "Triple threat: PTS vs AST (face size = REB)", ppg_axis: "Points per game", apg_axis: "Assists per game",
    usg_axis: "Usage %", ts_axis_full: "True shooting %",
    rank_by: "Rank players by",
    radar_chart: "Type A: the multidimensional wing (normalized)",
    engine_chart: "Type B: the offensive engine (scoring + playmaking)", pts_scored: "Points scored", pts_created: "Points created (est.)", total_prod: "Total points production",
    whatif_chart: "Usage-adjusted efficiency: Deni vs. Luka", per_game_stats: "Per game stats",
    wi_actual: "Deni (actual - 28% USG)", wi_proj: "Deni (projected @ {u}% USG)", wi_luka: "Luka (actual)",
    cat_points: "Points", cat_reb: "Rebounds", cat_ast: "Assists",

    // about me
    about_title: "About the Creator",
  },

  he: {
    skip: "דלג לתוכן",
    brand_a: "ישראלים ב-NBA",
    brand_b: "אנליטיקס",
    style: "סגנון",
    player: "שחקן",
    page: "עמוד",
    source: "קוד המקור ב-GitHub",
    loading: "טוען…",
    load_error: "לא הצלחנו לטעון את נתוני הדשבורד. רעננו את העמוד כדי לנסות שוב.",
    data_updated: "הרצה יומית אחרונה",
    games_tracked: "משחקים של {name} העונה",

    page_dashboard: "לוח ראשי",
    page_career: "ניתוח קריירה",
    page_league: "מגמות בליגה",
    page_raw: "נתונים גולמיים",
    page_shots: "מפות זריקה",
    page_deepdive: "מחקר: צלילה לעומק",
    page_project: "על הפרויקט",
    page_about: "עליי",

    hero_sub: "ניתוח ביצועים 360° · עונת {season}",
    intro_dashboard: "העונה של {name} במבט אחד: ממוצעים למשחק עם השינוי לעומת העונה הקודמת, ואחריהם כל משחק משלוש העונות האחרונות. העמודות הן נקודות (בצבע ההדגשה לניצחון, באדום להפסד), והקו הוא דקות משחק.",
    no_games_yet: "{name} עוד לא שיחק משחק NBA. כדאי לחזור כשהעונה תיפתח.",
    no_games_season: "{name} עוד לא שיחק משחק בעונת {season}, ולכן כרטיסי העונה יופיעו אחרי המשחק הראשון. הגרפים למטה מציגים עונות קודמות.",
    rank_drives: "<b>מקום {n} ב-NBA בחדירות למשחק</b> בעונת {season} ({v} למשחק).",
    rank_ft: "<b>מקום {n} בקליעות עונשין</b> בעונת {season} ({v}).",

    pace_title: "העונה מול העונה שעברה, באותה נקודה",
    pace_pick: "מדד להשוואה",
    pace_btn_PTS: "נקודות", pace_btn_REB: "ריבאונדים", pace_btn_AST: "אסיסטים",
    pace_PTS: "נקודות", pace_REB: "ריבאונדים", pace_AST: "אסיסטים",
    pace_text: "אחרי {n} משחקים: <b>{now}</b> {stat} למשחק, לעומת <b>{then}</b> באותה נקודה בעונת {prev}. את העונה ההיא הוא סיים עם {full}.",
    pace_no_prev: "אחרי {n} משחקים: <b>{now}</b> {stat} למשחק. בעונת {prev} הוא שיחק {m} משחקים, ולכן אין נקודה זהה להשוואה.",
    pace_note: "כל קו הוא הממוצע עד אותו משחק. תחילת הקו קופצת כי למשחק אחד יש שם משקל גדול. הקו המקווקו מסמן את היום.",
    pace_x: "משחקים", pace_y: "ממוצע עד כה", pace_game: "משחק",

    last_game: "משחק אחרון",
    fresh_title: "עד כמה כל מספר עדכני",
    fresh_games: "יומני משחק", fresh_shots: "מיקומי זריקות", fresh_adv: "שיעור שימוש ו-Net Rating", fresh_race: "אולסטארים ומובילי העונשין", fresh_trends: "מגמות בליגה",
    fresh_games_v: "{n} משחקים, האחרון ב-{d}", fresh_shots_v: "ל-{n} מתוך {all} זריקות יש מיקום", fresh_season: "עונת {season}", fresh_none: "עדיין אין",
    fresh_ok: "העונה", fresh_old: "האחרון שיש",
    fresh_late: "הרענון היומי לא רץ כבר {n} ימים.",
    fresh_note: "stats.nba.com הפסיק לענות לבקשות אוטומטיות באוקטובר 2026. מאז המשחקים והזריקות של העונה מגיעים מהמקורות הפומביים של ESPN. כל השאר שומר על הטבלה התקינה האחרונה, והעונה שלה כתובה לידה.",
    kpi_pts: "נקודות למשחק", kpi_reb: "ריבאונדים למשחק", kpi_ast: "אסיסטים למשחק", kpi_min: "דקות למשחק",
    kpi_fg: "אחוז מהשדה", kpi_3p: "אחוז לשלוש", kpi_ft: "אחוז מהעונשין", kpi_gp: "משחקים",
    kpi_caption: "▲▼ השינוי מושווה לעונה המלאה הקודמת (ממוצע למשחק; אחוזי קליעה בנקודות אחוז).",
    impact: "השפעה בעונת {season}",
    points: "נקודות", minutes: "דקות", pts_win: "נקודות (ניצחון)", pts_loss: "נקודות (הפסד)", avg_min: "ממוצע דקות ({v})", avg_pts: "ממוצע נקודות: {v}",

    career_title: "{name} — ניתוח מסלול הקריירה",
    intro_career: "איך המשחק של {name} התפתח עונה אחרי עונה. נתונים למשחק מראים תפוקה גולמית; נתונים ל-36 דקות מנטרלים את כמות הדקות, כך שאפשר להשוות בהגינות עונה מהספסל לעונה בחמישייה. שיעור השימוש ואחוז הקליעה האמיתי מראים כמה גדול התפקיד וכמה ביעילות הוא קולע בו.",
    no_career: "אין עדיין מספיק נתוני קריירה כדי לשרטט מגמה.",
    per_game: "נתונים למשחק", per36: "ל-36 דקות",
    usage: "שיעור שימוש (Usage)", usage_note: "החלק ממהלכי הקבוצה שהשחקן מסיים כשהוא על המגרש. גבוה (מעל 30%): קלעים ראשיים כמו לוקה או יאניס. נמוך (מתחת ל-15%): שחקני תפקיד.",
    usage_axis: "Usage %", league_avg_usg: "ממוצע ליגה (20%)",
    ts: "אחוז קליעה אמיתי (TS%)", ts_note: "מדד יעילות שמחשיב זריקה לשלוש כשווה פי 1.5 וכולל זריקות עונשין. עילית: מעל 60% (קרי, יוקיץ'). ממוצע: כ-58%. חלש: מתחת ל-52%.",
    ts_axis: "TS %", league_avg_ts: "ממוצע ליגה (58%)", season: "עונה",

    league_title: "מגמות ליגה ומדדים מתקדמים",
    intro_league: "הקשר מכלל הליגה שלא נוגע לשחקן אחד: כמה כל קבוצה נשענת על הכוכב שלה, ומי מוביל את ה-NBA ביצירת שלשות, בסחיטת עבירות ובחדירות לסל.",
    helio_title: "1. התקפות סביב כוכב: תפוקת הקבוצה מול הכוכב",
    helio_note: "כמה מההתקפה של הקבוצה מגיע מהכוכב הגדול שלה? (נקודות + נקודות שיצר)",
    helio_chart: "תלות התקפית (ממוין לפי התקפת הקבוצה)",
    team_ppg: "ממוצע נקודות קבוצתי", star_output: "תפוקה כוללת של הכוכב", points_prod: "תפוקת נקודות",
    league_old: "הטבלאות האלה הן מעונת {season}. ממשק המעקב של ה-NBA לא עונה מאוקטובר 2026, ולכן הטבלאות של העונה הזאת עוד לא כאן.",
    league_live: "טבלאות מעונת {season} עד עכשיו.",
    no_league: "נתוני מגמות הליגה עוד לא נמצאים בתמונת הנתונים הנוכחית. הם יתמלאו אחרי הרענון היומי הבא שיגיע לממשקי המעקב של ה-NBA.",
    leaderboards: "2. טבלאות מובילים",
    snipers: "מייצרי שלשות", snipers_note: "הטובים ביותר ביצירת זריקות לשלוש לחברים.",
    magnets: "מגנטים לעבירות", magnets_note: "הכי הרבה עבירות שנסחטו (PFD).",
    rim: "לחץ על הטבעת", rim_note: "הכי הרבה חדירות למשחק.",
    no_data: "אין נתונים",
    col_rank: "#", col_player: "שחקן", col_team: "קבוצה", col_ast3: "אסיסטים לשלוש", col_ast: "סה״כ אסיסטים",
    col_pfd: "עבירות שנסחטו", col_drives: "חדירות למשחק", col_drive_pts: "נקודות מחדירות",

    raw_title: "{name} — נתונים גולמיים ומגמות לבחירה",
    intro_raw: "כל העמודות שממשק הסטטיסטיקה של ה-NBA מחזיר על הקריירה של {name}, יחד עם המדדים המתקדמים. בחרו מדדים כדי להציג אותם יחד לאורך זמן (Ctrl או ⌘ לבחירה מרובה), או קראו את הטבלה למטה.",
    no_raw: "אין עדיין נתוני קריירה.",
    trend_viewer: "מציג מגמות אינטראקטיבי", select_metrics: "בחירת מדדים", custom_trends: "מגמות לבחירה",
    career_table: "טבלת נתוני קריירה",

    shots_title: "{name} — ניתוח זריקות",
    intro_shots: "כל זריקה לסל של {name}, במקום שבו היא נלקחה על חצי מגרש. עברו לתצוגת 12 האזורים כדי לראות אחוזי קליעה לפי אזור (כחול מתחת ל-35%, צהוב 35–45%, אדום מ-45% ומעלה), או הפעילו מצב השוואה כדי להציג שתי עונות זו לצד זו.",
    no_shots: "אין עדיין נתוני זריקות עבור {name}.",
    compare_mode: "מצב השוואה", season_a: "עונה א׳", season_b: "עונה ב׳", map_style: "סוג מפה",
    shot_chart: "מפת זריקות", zone_eff: "יעילות ב-12 אזורים", made: "קלע", missed: "החטיא",
    shot_title: "מפת זריקות {season}", zone_title: "יעילות לפי אזור {season}", no_data_title: "{season} - אין נתונים",
    download_png: "הורדת PNG",

    deep_title: "{name} — השוואה לאולסטארים",
    intro_deep: "מעבדת מחקר שמודדת את העונה הנוכחית של {name} מול אולסטארים אמיתיים. לשונית ״רף ייחוס״ משתמשת בנתונים הסופיים של אולסטארי 2024-25, רף קבוע שלא זז. לשונית ״המרוץ״ משתמשת בנתונים העדכניים ביותר שיש לנו על אותם שחקנים, והעונה כתובה על הלשונית.",
    scouting_summary: "לקריאה: מה המספרים אומרים על {name}",
    ft_title: "עונת {season}: מובילי זריקות העונשין (10 הראשונים)",
    sort_by: "מיון הטבלה לפי", ft_att: "סה״כ ניסיונות", ft_made: "סה״כ קליעות", ft_pct: "אחוז",
    col_games: "משחקים", col_made: "סה״כ קליעות", col_att: "סה״כ ניסיונות",
    no_games_deep: "{name} עוד לא שיחק משחק NBA העונה, ולכן מעבדת ההשוואה לאולסטארים תופעל אחרי שיירשמו נתוני משחק.",
    tab_bench: "רף ייחוס (אולסטארי {season})", tab_race: "המרוץ (נתוני אולסטארים {season})",
    no_allstar: "עדיין לא נמצאו נתוני אולסטארים לעונת {season}.",
    comparing_bench: "משווה את הנתונים <b>הנוכחיים</b> של {name} לנתונים <b>הסופיים</b> של אולסטארי {season}.",
    comparing_race: "משווה את הנתונים <b>הנוכחיים</b> של {name} לנתונים <b>הנוכחיים ({season})</b> של אותה קבוצת אולסטארים.",
    comparing_race_old: "משווה את הנתונים <b>הנוכחיים</b> של {name} לנתוני <b>{season}</b> של אותם אולסטארים. שירות הסטטיסטיקה של ה-NBA לא עונה מאוקטובר 2026, ולכן הנתונים שלהם מהעונה עוד לא כאן.",
    s_thresh_bench: "1. רף האולסטאר", s_thresh_race: "1. רף המרוץ",
    s_triple: "2. האיום המשולש", s_triple_race: "2. האיום המשולש ({season})",
    s_sep: "3. גרף הפרדה (שימוש מול יעילות)", s_sep_race: "3. גרף הפרדה (ביצועי {season})",
    s_table: "4. טבלת השוואה מלאה", s_table_race: "4. טבלת {season}",
    s_cases: "5. מקרי בוחן מתקדמים", s_cases_race: "5. מקרי בוחן מתקדמים ({season})",
    s_whatif: "6. מה אם: יעילות דני מול לוקה", whatif_note: "איך דני היה נראה עם שיעור השימוש של לוקה דונצ׳יץ׳ (37.9%)? המספרים של שני השחקנים כאן קבועים, מתחילת עונת 2025-26.",
    thresh_chart: "רף האולסטאר", per_game_axis: "למשחק", allstar_avg: "ממוצע אולסטאר", entry: "{name} (רף כניסה)",
    verdict: "השורה התחתונה", pct_scoring: "אחוזון קליעה", pct_reb: "אחוזון ריבאונד", pct_play: "אחוזון מסירה",
    verdict_note: "משווה את {first} לסגל האולסטארים הנבחר. אחוזון {p} בקליעה פירושו שהוא קולע יותר מ-{n}% מהקבוצה.",
    v_star: "<b>ברמת אולסטאר</b>: {first} נמצא בחצי העליון של האולסטארים (אחוזון ממוצע {p}).",
    v_border: "<b>על הגבול</b>: {first} תחרותי מול האולסטארים בדרג התחתון (אחוזון ממוצע {p}).",
    v_dev: "<b>בהתפתחות</b>: {first} מראה הבזקים אבל עדיין מאחורי חבורת האולסטארים (אחוזון ממוצע {p}).",
    triple_chart: "האיום המשולש: נקודות מול אסיסטים (גודל הפנים = ריבאונדים)", ppg_axis: "נקודות למשחק", apg_axis: "אסיסטים למשחק",
    usg_axis: "Usage %", ts_axis_full: "אחוז קליעה אמיתי",
    rank_by: "דירוג השחקנים לפי",
    radar_chart: "סוג A: הכנף הרב-ממדי (מנורמל)",
    engine_chart: "סוג B: מנוע ההתקפה (קליעה + מסירה)", pts_scored: "נקודות שקלע", pts_created: "נקודות שיצר (הערכה)", total_prod: "תפוקת נקודות כוללת",
    whatif_chart: "יעילות מותאמת שימוש: דני מול לוקה", per_game_stats: "נתונים למשחק",
    wi_actual: "דני (בפועל - 28% שימוש)", wi_proj: "דני (תחזית ב-{u}% שימוש)", wi_luka: "לוקה (בפועל)",
    cat_points: "נקודות", cat_reb: "ריבאונדים", cat_ast: "אסיסטים",

    about_title: "על היוצר",
  },
};

/* Long-form blocks (HTML). Kept apart from the short strings so both languages read as prose. */
const I18N_BLOCKS = {
  en: {
    project: `
      <p class="page-intro">This dashboard follows every active Israeli NBA player (Deni Avdija, Ben Saraf, Danny Wolf and Emanuel Sharp) through the season. It started as a Streamlit app and now runs as a plain static site on GitHub Pages, so it opens instantly and never has to wake a server.</p>

      <h3>How the data gets here</h3>
      <ol class="pipeline">
        <li><b>Fetch</b><code>fetch_data.py</code> calls the NBA stats API through <code>nba_api</code>. It has not answered since October 2026, so <code>espn_refresh.py</code> then fills this season's games and shots from ESPN's public feeds.</li>
        <li><b>Store</b>Everything lands in one pickle, <code>nba_data.pkl</code>, versioned in the repo so every day's data is in the history.</li>
        <li><b>Build</b><code>build_data.py</code> turns that pickle into small JSON files: one per player plus shared league data and the court-zone geometry.</li>
        <li><b>Serve</b>This page (HTML, CSS and JavaScript with a bundled copy of Plotly) reads those JSON files and draws every chart in the browser.</li>
      </ol>
      <p>A GitHub Actions workflow runs steps 1 to 3 every day, after the West Coast games finish, and commits the new data. The side panel shows when that last happened, and the Dashboard page lists how fresh each part is. The seasons roll over by themselves: from October the dashboard treats the new season as current.</p>

      <h3>What each page answers</h3>
      <ul>
        <li><b>Dashboard</b>: how is he doing this season compared with last? Eight season cards with deltas, his running average against last season at the same number of games, then a game-by-game chart for each of the last three seasons.</li>
        <li><b>Career Analysis</b>: how has his role and efficiency grown? Per game, per 36 minutes, usage rate and true shooting by season.</li>
        <li><b>League Trends</b>: context from the whole league, such as how star-dependent each offense is and who leads in creating threes, drawing fouls and driving.</li>
        <li><b>Raw Data</b>: the full career table, and a trend viewer to plot any metric.</li>
        <li><b>Shot Maps</b>: where he shoots from and how well, as individual shots or as 12 court zones coloured by field-goal percentage, with a two-season compare mode.</li>
        <li><b>Research: Deep Dive</b>: is he an All-Star? His current numbers against a fixed 2024-25 All-Star benchmark and against the same All-Stars' latest numbers: percentile verdict, scatter plots with headshots, a ranking table, a radar profile and an estimate of total offensive output.</li>
      </ul>

      <h3>Metrics used</h3>
      <dl class="glossary">
        <dt>Per 36</dt><dd>A per-game stat scaled to 36 minutes (stat ÷ minutes × 36), so players with different minutes can be compared.</dd>
        <dt>USG%</dt><dd>Usage rate: the share of team possessions a player ends with a shot, free throws or a turnover while on the floor. League average is about 20%.</dd>
        <dt>TS%</dt><dd>True shooting: points ÷ (2 × (FGA + 0.44 × FTA)). One number for scoring efficiency that credits threes and free throws. League average is about 58%.</dd>
        <dt>Percentile</dt><dd>The share of the All-Star group a player beats in a stat. The verdict averages the scoring, rebounding and playmaking percentiles.</dd>
        <dt>Points created</dt><dd>Assists × 2.3, a common rough estimate of the points a pass leads to (most assists set up twos, some set up threes).</dd>
        <dt>12 zones</dt><dd>The NBA's shot zones (restricted area, paint, five mid-range areas, two corners and three above-the-break areas) redrawn as polygons on the court.</dd>
      </dl>

      <h3>Built with</h3>
      <p>Python (pandas, NumPy, nba_api) for the data, GitHub Actions for the daily refresh, and plain HTML, CSS and JavaScript with Plotly.js for the front end. No framework and no build step. The original Streamlit version (<code>app.py</code>) is still in the repository.</p>

      <h3>Limits worth knowing</h3>
      <ul>
        <li>Numbers are as fresh as the last daily run, not live during a game.</li>
        <li>League-wide tables (drives, passing, the All-Star numbers) come only from the NBA's own service. While it does not answer, the site keeps the last good table and writes its season next to it.</li>
        <li>The What-If chart uses fixed reference numbers for Deni and Luka; it illustrates the usage effect rather than tracking live stats.</li>
      </ul>`,

    about: `
      <div class="about-grid">
        <div>
          <img src="../profile_pic.png" alt="Ram Shiri" onerror="this.style.display='none'" />
          <h3 style="margin-top:12px">Ram Shiri</h3>
          <p><b>Data Engineering Student</b></p>
          <p><a href="https://rshiri.github.io/">Portfolio</a><br/>
          <a href="https://www.linkedin.com/in/ram-shiri-1a1056304/?originalSubdomain=il" target="_blank" rel="noopener">Connect on LinkedIn</a><br/>
          <a href="https://github.com/RShiri/nba-dashboard" target="_blank" rel="noopener">View source on GitHub</a></p>
        </div>
        <div>
          <h3>Hello!</h3>
          <p>I'm a <b>3rd year B.Sc. Data Engineering student</b> specializing in data science with a passion for building smart, practical solutions.</p>
          <p>I love combining creativity with technical skills to drive real-world impact, especially in the world of sports analytics.</p>
          <h3>Skills &amp; approach</h3>
          <ul>
            <li><b>Tech stack:</b> Python, Java, SQL, Pandas, Plotly, JavaScript</li>
            <li><b>Soft skills:</b> creative thinking, fast learning, hands-on problem solving</li>
            <li><b>Philosophy:</b> comfortable working with AI tools to accelerate development (like this dashboard!) while maintaining deep understanding of the core logic.</li>
          </ul>
          <h3>Passions</h3>
          <p>Basketball · Football · F1 racing · LEGO</p>
          <hr/>
          <div class="banner"><b>Open to work:</b> actively seeking a student or full-time position in software or data engineering to grow, contribute, and thrive in a dynamic environment.</div>
        </div>
      </div>`,

    scouting_deni_avdija: `
      <h4>A role that grew every year</h4>
      <p>Over his six full seasons Avdija's usage rate went from <b>11.8%</b> in 2020-21 to <b>28.5%</b> in 2025-26, and his scoring from 6.3 to 24.2 points a game. Efficiency did not fall with the volume: his true shooting was 51.5% as a rookie, 60.5% in 2024-25 and 60.0% in 2025-26.</p>
      <h4>What changed in 2025-26</h4>
      <ul>
        <li><b>Drives:</b> 19.4 a game, the most in the league, ahead of Jaylen Brown (19.1) and Shai Gilgeous-Alexander (18.8).</li>
        <li><b>Free throws:</b> 9.2 attempts a game, up from 5.2 the year before. He made 489, third in the league.</li>
        <li><b>Creation:</b> 6.7 assists a game, up from 3.9.</li>
      </ul>
      <p>These numbers come from the data stored in this project (the career, league trends and free throw pages).</p>`,

  },

  he: {
    project: `
      <p class="page-intro">הדשבורד הזה עוקב אחרי כל השחקנים הישראלים הפעילים ב-NBA (דני אבדיה, בן שרף, דני וולף ועמנואל שארפ) לאורך העונה. הוא התחיל כאפליקציית Streamlit ועכשיו רץ כאתר סטטי פשוט ב-GitHub Pages, כך שהוא נפתח מיד ואף פעם לא צריך להעיר שרת.</p>

      <h3>איך הנתונים מגיעים לכאן</h3>
      <ol class="pipeline">
        <li><b>שליפה</b><code>fetch_data.py</code> פונה לממשק הסטטיסטיקה של ה-NBA דרך <code>nba_api</code>. הוא לא עונה מאוקטובר 2026, ולכן <code>espn_refresh.py</code> משלים את המשחקים והזריקות של העונה מהמקורות הפומביים של ESPN.</li>
        <li><b>שמירה</b>הכול נשמר בקובץ pickle אחד, <code>nba_data.pkl</code>, שמנוהל בגרסאות בתוך הריפו כך שהנתונים של כל יום נשמרים בהיסטוריה.</li>
        <li><b>בנייה</b><code>build_data.py</code> הופך את הקובץ לקובצי JSON קטנים: אחד לכל שחקן, ועוד נתוני ליגה משותפים וגאומטריית אזורי המגרש.</li>
        <li><b>הצגה</b>העמוד הזה (HTML,‏ CSS ו-JavaScript עם עותק מקומי של Plotly) קורא את קובצי ה-JSON ומצייר כל גרף בדפדפן.</li>
      </ol>
      <p>תהליך GitHub Actions מריץ את שלבים 1 עד 3 כל יום, אחרי שמשחקי החוף המערבי נגמרים, ושומר את הנתונים החדשים. בפאנל הצד מופיע מתי זה קרה לאחרונה, ובלוח הראשי כתוב עד כמה כל חלק עדכני. העונות מתחלפות לבד: מאוקטובר הדשבורד מתייחס לעונה החדשה כעונה הנוכחית.</p>

      <h3>על מה כל עמוד עונה</h3>
      <ul>
        <li><b>לוח ראשי</b>: איך הוא עושה העונה לעומת העונה שעברה? שמונה כרטיסי עונה עם השינוי, הממוצע המצטבר מול העונה שעברה באותו מספר משחקים, ואחריהם גרף משחק-אחר-משחק לכל אחת משלוש העונות האחרונות.</li>
        <li><b>ניתוח קריירה</b>: איך התפקיד והיעילות שלו גדלו? נתונים למשחק, ל-36 דקות, שיעור שימוש ואחוז קליעה אמיתי לפי עונה.</li>
        <li><b>מגמות בליגה</b>: הקשר מכל הליגה, למשל כמה כל התקפה תלויה בכוכב שלה ומי מוביל ביצירת שלשות, סחיטת עבירות וחדירות.</li>
        <li><b>נתונים גולמיים</b>: טבלת הקריירה המלאה, ומציג מגמות לכל מדד.</li>
        <li><b>מפות זריקה</b>: מאיפה הוא זורק וכמה טוב, כזריקות בודדות או כ-12 אזורים צבועים לפי אחוז קליעה, עם מצב השוואה בין שתי עונות.</li>
        <li><b>מחקר: צלילה לעומק</b>: האם הוא אולסטאר? הנתונים הנוכחיים שלו מול רף קבוע של אולסטארי 2024-25 ומול הנתונים העדכניים של אותם אולסטארים: אחוזונים ושורה תחתונה, גרפי פיזור עם תמונות, טבלת דירוג, פרופיל רדאר והערכה של התפוקה ההתקפית הכוללת.</li>
      </ul>

      <h3>המדדים</h3>
      <dl class="glossary">
        <dt>ל-36 דקות</dt><dd>נתון למשחק שמוגדל ל-36 דקות (נתון ÷ דקות × 36), כדי להשוות בין שחקנים שמשחקים כמות דקות שונה.</dd>
        <dt>USG%</dt><dd>שיעור שימוש: החלק מהפוזשנים של הקבוצה שהשחקן מסיים בזריקה, בזריקות עונשין או באיבוד כשהוא על המגרש. ממוצע הליגה בערך 20%.</dd>
        <dt>TS%</dt><dd>אחוז קליעה אמיתי: נקודות ÷ (2 × (ניסיונות מהשדה + 0.44 × ניסיונות עונשין)). מספר אחד ליעילות קליעה שמזכה שלשות וזריקות עונשין. ממוצע הליגה בערך 58%.</dd>
        <dt>אחוזון</dt><dd>החלק מקבוצת האולסטארים שהשחקן עוקף בנתון מסוים. השורה התחתונה היא ממוצע אחוזוני הקליעה, הריבאונד והמסירה.</dd>
        <dt>נקודות שיצר</dt><dd>אסיסטים × 2.3, הערכה מקובלת וגסה לנקודות שמסירה מובילה אליהן (רוב האסיסטים מובילים לשתיים, חלקם לשלוש).</dd>
        <dt>12 אזורים</dt><dd>אזורי הזריקה הרשמיים של ה-NBA (אזור מוגבל, צבע, חמישה אזורי חצי מרחק, שתי פינות ושלושה אזורים מעל הקשת) מצוירים כמצולעים על המגרש.</dd>
      </dl>

      <h3>טכנולוגיות</h3>
      <p>Python (pandas,‏ NumPy,‏ nba_api) לנתונים, GitHub Actions לרענון היומי, ו-HTML,‏ CSS ו-JavaScript פשוטים עם Plotly.js לצד הלקוח. בלי פריימוורק ובלי שלב בנייה. גרסת ה-Streamlit המקורית (<code>app.py</code>) עדיין נמצאת בריפו.</p>

      <h3>מגבלות שכדאי להכיר</h3>
      <ul>
        <li>המספרים עדכניים לפי ההרצה היומית האחרונה, לא בזמן אמת במהלך משחק.</li>
        <li>טבלאות של כל הליגה (חדירות, מסירות, נתוני האולסטארים) מגיעות רק מהשירות של ה-NBA. כל עוד הוא לא עונה, האתר שומר על הטבלה התקינה האחרונה וכותב לידה את העונה שלה.</li>
        <li>גרף ה״מה אם״ משתמש במספרי ייחוס קבועים לדני וללוקה; הוא ממחיש את השפעת שיעור השימוש ולא עוקב אחרי נתונים חיים.</li>
      </ul>`,

    about: `
      <div class="about-grid">
        <div>
          <img src="../profile_pic.png" alt="רם שירי" onerror="this.style.display='none'" />
          <h3 style="margin-top:12px">רם שירי</h3>
          <p><b>סטודנט להנדסת נתונים</b></p>
          <p><a href="https://rshiri.github.io/">תיק העבודות</a><br/>
          <a href="https://www.linkedin.com/in/ram-shiri-1a1056304/?originalSubdomain=il" target="_blank" rel="noopener">לפרופיל הלינקדאין</a><br/>
          <a href="https://github.com/RShiri/nba-dashboard" target="_blank" rel="noopener">קוד המקור ב-GitHub</a></p>
        </div>
        <div>
          <h3>שלום!</h3>
          <p>אני <b>סטודנט שנה שלישית לתואר ראשון בהנדסת נתונים</b> עם התמחות במדעי הנתונים, ואוהב לבנות פתרונות חכמים ומעשיים.</p>
          <p>אני אוהב לשלב יצירתיות עם יכולות טכניות כדי להשפיע בעולם האמיתי, ובמיוחד בעולם האנליטיקה של הספורט.</p>
          <h3>כישורים וגישה</h3>
          <ul>
            <li><b>טכנולוגיות:</b> Python,‏ Java,‏ SQL,‏ Pandas,‏ Plotly,‏ JavaScript</li>
            <li><b>כישורים רכים:</b> חשיבה יצירתית, למידה מהירה, פתרון בעיות בידיים</li>
            <li><b>גישה:</b> עובד בנוחות עם כלי AI כדי להאיץ פיתוח (כמו הדשבורד הזה!) תוך הבנה עמוקה של הלוגיקה שבבסיס.</li>
          </ul>
          <h3>תחביבים</h3>
          <p>כדורסל · כדורגל · פורמולה 1 · לגו</p>
          <hr/>
          <div class="banner"><b>פתוח להצעות:</b> מחפש באופן פעיל משרת סטודנט או משרה מלאה בהנדסת תוכנה או נתונים, כדי לצמוח, לתרום ולהצליח בסביבה דינמית.</div>
        </div>
      </div>`,

    scouting_deni_avdija: `
      <h4>תפקיד שגדל כל שנה</h4>
      <p>בשש העונות המלאות שלו, שיעור השימוש של אבדיה עלה מ-<b>11.8%</b> ב-2020-21 ל-<b>28.5%</b> ב-2025-26, והנקודות למשחק עלו מ-6.3 ל-24.2. היעילות לא נפלה עם הנפח: אחוז הקליעה האמיתי היה 51.5% בעונה הראשונה, 60.5% ב-2024-25 ו-60.0% ב-2025-26.</p>
      <h4>מה השתנה ב-2025-26</h4>
      <ul>
        <li><b>חדירות:</b> 19.4 למשחק, הכי הרבה בליגה, לפני ג׳יילן בראון (19.1) ושיי גילג׳ס-אלכסנדר (18.8).</li>
        <li><b>זריקות עונשין:</b> 9.2 ניסיונות למשחק לעומת 5.2 בעונה שלפני. הוא קלע 489, מקום שלישי בליגה.</li>
        <li><b>יצירה:</b> 6.7 אסיסטים למשחק לעומת 3.9.</li>
      </ul>
      <p>המספרים האלה מגיעים מהנתונים ששמורים בפרויקט הזה (עמודי הקריירה, מגמות הליגה ומובילי העונשין).</p>`,

  },
};
