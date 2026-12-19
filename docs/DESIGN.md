# Why I made each choice

### Standard time for the data, wall clock for the model
Both sources never change their clocks, so every year has the right number of hours and nothing is doubled in November. But people get up by the clock on the wall. So the rows stay on standard time and only the `hour` feature is converted.

*Not picked:* converting everything to Toronto time. That makes one missing hour and one doubled hour each year.

### No demand newer than 48 hours
The forecast for a whole day is made the morning before. At that moment, yesterday is the last full day. The hour we want is tomorrow. So "24 hours ago" has not happened yet for most of the day.

*Not picked:* using demand from 24 hours ago. The score would look much better and it would be fake.

### Cut by time, never at random
Two hours next to each other are almost the same. With a random cut, one lands in training and its neighbour in the test, and the model has basically seen the answer.

### Learn the change from the last 7 days
On the 2024 tuning year this took the trees from 589 MW off to 430 MW off, and the average lean from 457 MW too low to 29 MW too low.

*Not picked:* training again every month with fresh data. That also works and real companies do it. It is slower, and this fix was simpler. Doing both would probably be best.

### A range that updates every hour
I tried learning one fixed amount of widening from the year before. On 2024 it held 76% of the time. Looking back over the last 30, 60, 90 or 180 days all came out close to 80%. I picked 30 days because it was the best on the hottest days (74% against 67% to 70%).

*Not picked:* guessing that the misses follow a bell curve. They do not. Heat waves make one side much longer.

### Trees and a linear model, no neural network
There are about 52,000 training hours and 11 columns. Trees are strong on tables this size and train in seconds on a laptop. The linear model is there to show what the extra complexity buys: 3.7% off with weather, against 2.8% for the trees. Without weather they are nearly tied.

### Two versions, with and without weather
Using the real temperature makes the score look better than real life. Leaving it out makes it look worse. Showing both is more honest than picking one.

### What I would change for a real grid
- Use archived weather forecasts, not the real temperature
- Add more cities, humidity, sunshine and wind
- Add the days people take off that are not official holidays
- Train again every month
- Watch the range every day and send a warning when it holds less than 70% of the time
