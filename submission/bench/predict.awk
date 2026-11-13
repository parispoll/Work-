BEGIN {FS=","; n=540486/334863; edge=30491458/1851744; tree=n*log(540486)/log(334863); print "backend,workers,P_s,attraction_s,tree_s,centers_s,walk_s,normalize_s,gradient_s,total_s"}
function median(a,b,c) {if(a>b) {if(b>c) return b; return a>c?c:a}; if(a>c) return a; return b>c?c:b}
$1=="com-Amazon" {for(i=5;i<=11;i++) sample[$4,i]=$i; if($4!=3) next; printf "%s,%s",$2,$3; total=0; for(i=5;i<=11;i++){x=median(sample[1,i],sample[2,i],sample[3,i])*(i<=6?edge:(i<=9?tree:n)); printf ",%.9f",x; total+=x}; printf ",%.9f\n",total}
