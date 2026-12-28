// ===================================================================
// ch13_layout.c -- Section 13.8, site layout: is the gain of annealing a property of one invented site?
// 30 invented sites (20 places, flows as in ch13_experiments.py), 20 runs of each method, 20,000 evaluations a run:
//   steep    : from random starts, always the best of all 190 exchanges (the simple search of the chapter)
//   restarts : from random starts, every improvement is taken at once
//   anneal   : temperature 500 to 100
// "Best known" is the best of all runs and of 20 long annealing runs.  Prints one JSON line (key "sites" of ch13_results.json).
//   gcc -O3 ch13_layout.c -o ch13_layout -lm && ./ch13_layout
// ===================================================================
#include <stdio.h>
#include <stdlib.h>
#include <math.h>
#include <stdint.h>
static uint64_t s=88172645463325252ULL; static double U(){s^=s<<13;s^=s>>7;s^=s<<17;return (s>>11)*0x1p-53;}
#define N 20
static double F[N][N],D[N][N];
static double cost(int*p){double c=0;for(int i=0;i<N;i++)for(int j=0;j<i;j++)c+=F[i][j]*D[p[i]][p[j]];return c;}
static double delta(int*p,int a,int b){double d=0;for(int k=0;k<N;k++)if(k!=a&&k!=b)d+=(F[a][k]-F[b][k])*(D[p[b]][p[k]]-D[p[a]][p[k]]);return d;}
static void perm(int*p){for(int i=0;i<N;i++)p[i]=i;for(int i=N-1;i;i--){int j=U()*(i+1),t=p[i];p[i]=p[j];p[j]=t;}}
static double anneal(double T0,double T1,int n){int p[N];perm(p);double c=cost(p),b=c;for(int t=1;t<=n;t++){double T=T0*pow(T1/T0,(double)t/n);int i=U()*N,j=U()*(N-1);if(j>=i)j++;double d=delta(p,i,j);if(d<=0||U()<exp(-d/T)){int q=p[i];p[i]=p[j];p[j]=q;c+=d;if(c<b)b=c;}}return b;}
static double restarts(int n){double b=1e18;while(n>0){int p[N];perm(p);double c=cost(p);n--;int stop=0;while(!stop&&n>0){stop=1;double bd=-1e-9;int bi=0,bj=0;for(int i=0;i<N&&n>0;i++)for(int j=0;j<i&&n>0;j++){n--;double d=delta(p,i,j);if(d<bd){int q=p[i];p[i]=p[j];p[j]=q;c+=d;stop=0;}}}if(c<b)b=c;}return b;}
static double steep(int n){double b=1e18;while(n>0){int p[N];perm(p);double c=cost(p);for(;;){double bd=1e9;int bi=0,bj=0;for(int i=0;i<N;i++)for(int j=0;j<i;j++){n--;double d=delta(p,i,j);if(d<bd){bd=d;bi=i;bj=j;}}if(bd>=-1e-9)break;int q=p[bi];p[bi]=p[bj];p[bj]=q;c+=bd;}if(c<b)b=c;}return b;}
int main(){double gs=0;int ws=0;for(int i=0;i<N;i++)for(int j=0;j<N;j++)D[i][j]=20*(abs(i%5-j%5)+abs(i/5-j/5));int win=0,wb=0;double gr=0,ga=0,br=0,ba=0;
for(int q=0;q<30;q++){for(int i=0;i<N;i++)for(int j=0;j<i;j++)F[i][j]=F[j][i]=U()<.35?1+(int)(U()*20):0;
 double st=0,best=1e18,r=0,a=0,mr=1e18,ma=1e18;for(int k=0;k<20;k++){double x=restarts(20000),y=anneal(500,100,20000);r+=x/20;a+=y/20;st+=steep(20000)/20;if(x<mr)mr=x;if(y<ma)ma=y;}
 for(int k=0;k<20;k++){double z=anneal(500,50,400000);if(z<best)best=z;}if(mr<best)best=mr;if(ma<best)best=ma;
 gr+=r/best-1;ga+=a/best-1;br+=mr/best-1;ba+=ma/best-1;win+=a<r;gs+=st/best-1;ws+=a<st;wb+=ma<=mr;}
printf("{\"steep\": %.6f, \"restarts\": %.6f, \"anneal\": %.6f, \"wins_steep\": %d, \"wins_restarts\": %d}\n",gs/30,gr/30,ga/30,ws,win);return 0;}
