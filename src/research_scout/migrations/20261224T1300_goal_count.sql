-- the week's goal asks for more useful cards than the lane's average week (goal.py, rule
-- `above-average@1`), where the first rule asked for one card in every case.
--
-- `need` is how many useful cards of its week meet the goal, and `had` how many of them the
-- lane had when the goal was set. A row written under the first rule has neither, and is
-- read as a goal of one card.
ALTER TABLE weekly_goals ADD COLUMN need INTEGER;
ALTER TABLE weekly_goals ADD COLUMN had INTEGER;
ALTER TABLE weekly_goals ADD COLUMN twin_need INTEGER;
ALTER TABLE weekly_goals ADD COLUMN twin_had INTEGER;
