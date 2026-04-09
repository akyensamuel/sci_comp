set terminal pngcairo size 1200,700 enhanced font "Arial,12"
set grid
set key outside
set datafile commentschars "#"

# Task 1: Iteration vs f(x)

set output "task1_convergence.png"
set title "Task 1: Iteration vs f(x)"
set xlabel "Iteration"
set ylabel "f(x)"
plot \
    "data.dat" using 1:2 with linespoints lw 2 pt 7 title "Bisection", \
    "data.dat" using 1:3 with linespoints lw 2 pt 5 title "Secant", \
    "data.dat" using 1:4 with linespoints lw 2 pt 9 title "Newton", \
    "data.dat" using 1:5 with linespoints lw 2 pt 11 title "Fixed-Point"


# Task 2: Euler comparison
 
set output "task2_step_comparison.png"
set title "Task 2: Euler Temperature at t=480 vs Step Size"
set xlabel "Step size (s)"
set ylabel "Temperature (K)"
plot \
    "task2_summary.dat" using 1:2 with linespoints lw 2 pt 7 title "Euler estimate", \
    "task2_summary.dat" using 1:3 with linespoints lw 2 pt 5 title "Exact (provided)"
