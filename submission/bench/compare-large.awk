BEGIN {FS=OFS=","; print "backend,workers,phase,predicted_s,median_s,relative_error_pct"}
FNR==1 {if (NR==1) for(i=3;i<=10;i++) phase[i]=$i; next}
NR==FNR {for(i=3;i<=10;i++) predicted[$1,$2,i]=$i; next}
{total=0; for(i=5;i<=11;i++){t[$4,i-2]=$i; total+=$i}; t[$4,10]=total}
$4==3 {for(i=3;i<=10;i++) {a=t[1,i]; b=t[2,i]; c=t[3,i]; m=(a>b ? (b>c?b:(a>c?c:a)) : (a>c?a:(b>c?c:b))); p=predicted[$2,$3,i]; printf "%s,%s,%s,%.9f,%.9f,%.2f\n",$2,$3,phase[i],p,m,100*(m-p)/p}}
