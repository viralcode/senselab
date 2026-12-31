#include <algorithm>
inline void add(int *ix,double *sc,int j,double v){
 if(v<=sc[5])return;
 int k=5;
 while(k>0&&sc[k-1]<v){ix[k]=ix[k-1];sc[k]=sc[k-1];--k;}
 ix[k]=j;sc[k]=v;
}
extern "C" void advance(int n,int lo,int rows,double* block,int* ix,double* sc,int* plan){
 for(int t=0;t<rows;t++){
   int i=lo+t;
   for(int j=0;j<std::min(i+1,n);j++){
     double v=block[(long)t*n+j];
     add(ix+i*6,sc+i*6,j,v);
     if(i<n&&j<i)add(ix+j*6,sc+j*6,i,v);
   }
   if(i<n){
     for(int h=0;h<=6;h++){
       int a=h==0?i:ix[i*6+h-1];
       if(a>=0)std::copy(ix+a*6,ix+a*6+6,plan+i*42+h*6);
     }
   }
 }
}
