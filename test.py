from normit.time import *
x = Next(Interval.of(2024, 11, 21),
     RepeatingIntersection([Repeating(DAY, WEEK, value=4),
                            Repeating(DAY, MONTH, value=13)])).isoformat()

print(x)
