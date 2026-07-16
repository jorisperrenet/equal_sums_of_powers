# Equal sums of powers

There has lately been some interest in equal sums of powers on [math stackexchange](https://math.stackexchange.com/).

For example, finding a [(7, 4, 4)](https://math.stackexchange.com/questions/5143215/finding-more-solutions-to-seventh-powers-7-4-4-below-a-bound/5143865#5143865) which is when the sum of 4 seventh powers equals the sum of 4 other seventh powers.

The same can be said about fifth powers and near misses to a [(5, 1, 4)](https://math.stackexchange.com/questions/5142629/near-misses-to-the-fermat-quintic-threefold-x-15x-25x-35x-45x-55-0?noredirect=1#comment11102652_5142629).

This repo aims to provide people with optimized GPU code to compute these numbers.
To build the code, run:
```{bash}
make
```
The solutions will be outputted as `FOUND #...`.

**NOTE: the code has mostly been written by Gen AI, not by me personally. Since the validity of the output can easily be verified we can at least be sure that its output is correct. Yet, if the code has become impossible to read, then blame Gen AI and not me.**

As an example, here are all the (7, 4, 4) with a radius larger than 7000 that have been found by this program (so far).
```
❯ ./search_744_radius --radius-low 7000 --table-gib 6
6863+5330+2646+1411 = 6829+5434+3592+1277
6823+5799+3465+1141 = 6617+5971+4870+4222
6974+5289+4046+1733 = 6292+6171+5722+3259
7264+2731+1127+325  = 6704+6429+3435+1935
7447+2870+1983+787  = 7429+3829+3734+2631
7423+4163+3523+3130 = 7261+5748+2878+2016
7437+6026+4214+928  = 7424+6029+4506+2116 (Nuutti Kuosa, 11/12/2006)
7544+5785+5042+2365 = 7244+6742+3583+3167 (Jaroslaw Wroblewski, 05/28/2002)
7406+6532+4227+3993 = 6839+6756+6370+2949
7999+5402+3595+1703 = 7543+6521+6158+3769
8063+5048+3355+729  = 7484+6835+6036+662
8048+6101+4852+1276 = 7627+7246+3937+585  (Nuutti Kuosa, 11/12/2006)
8377+3867+2410+643  = 8339+4827+4585+2376
8429+4795+3789+2096 = 8326+5691+5351+1211
8445+5178+2256+97   = 8111+6967+4620+3838
8445+6080+4963+105  = 7945+7582+3287+2921
8557+6409+3573+1903 = 8143+7544+4640+115  (Nuutti Kuosa, 11/12/2006)
8536+7324+4975+1409 = 8312+7783+4489+1660
8745+7169+2133+846  = 8702+7207+5057+3807
8861+7181+1558+110  = 8231+7886+6992+2539
9196+5657+4078+2064 = 9083+6790+1121+893
```
