SELECTION_YEARS = [2000, 2001, 2002, 2003, 2005, 2006]
HOLDOUT_YEARS = [2007, 2008, 2009]
TRAIN_FROM = 1990

# Plantel inicial = todos os jogadores que jogam na época pela primeira equipa (stint 1), sem filtro de jogos:
# e o formato dos ficheiros de teste (Scoring/Goalies da época 2010 so com quem joga nessa época)
# "all": sem filtro (omissao) | "gp": GP >= ROSTER_MIN_GP | "gp_or_prior": GP >= minimo ou ja jogou antes | "prior"
ROSTER_RULE = "all"
# So usado pelas regras "gp" e "gp_or_prior" (medicao em outputs/roster_check.csv); nao afeta a omissao
ROSTER_MIN_GP = 30

# Alvo de (b): coach_change_mid | coach_change_off | coach_change_any
COACH_TARGET = "coach_change_mid"
COACH_TARGETS = ["coach_change_mid", "coach_change_any"]
