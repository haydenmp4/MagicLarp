// Shared integer coverage calculation for the host and the embedded PTX.
// The sum uses a 3x3 binomial kernel. A steep ramp tightens soft ramps while
// retaining fractional coverage on diagonals. Bound the deviation from the
// centre to protect single-pixel lines. Both operations are monotone so an
// Add dot cannot reduce coverage and a Remove dot cannot increase it.
#ifdef __CUDACC__
__device__
#endif
inline int coverageAA(int centre,int weightedSum,int amount){
    if(weightedSum==0 || weightedSum==4080)return centre;
    const int smooth=(weightedSum+8)>>4;
    int value=((smooth-48)*255+79)/159;
    int core=((centre-32)*255+95)/191;
    core=core<0?0:core>255?255:core;
    value=value<core-64?core-64:value>core+64?core+64:value;
    value=value<0?0:value>255?255:value;
    return (centre*(100-amount)+value*amount+50)/100;
}
