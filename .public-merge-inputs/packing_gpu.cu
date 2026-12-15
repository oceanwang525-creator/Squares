extern "C" __global__ void __launch_bounds__(1024) relax(float4* positions, float4* velocities,
    const int* neighbors, const float* lengths, float* energy,
    const int n, const int stride, const int steps, const float smoothing) {
    __shared__ float4 pose[1024];
    const int i=threadIdx.x, b=blockIdx.x, index=b*n+i;
    const float L=lengths[b]*.5f;
    float4 p=make_float4(0,0,0,0),v=p;
    if(i<n){p=positions[index];v=velocities[index];}
    for(int iteration=0;iteration<steps;++iteration){
        float co,si;
        sincosf(p.z,&si,&co);
        pose[i]=make_float4(p.x,p.y,co,si);
        __syncthreads();
        if(i<n){
            float h=.5f*(fabsf(co)+fabsf(si))-L;
            float wx=fmaxf(0.f,fabsf(p.x)+h),wy=fmaxf(0.f,fabsf(p.y)+h);
            float fx=-copysignf(wx,p.x),fy=-copysignf(wy,p.y);
            float torque=.5f*(wx+wy)*(si*co/fmaxf(smoothing,fabsf(co))-co*si/fmaxf(smoothing,fabsf(si)));
            float err=wx*wx+wy*wy;
            for(int k=0;k<stride;k++){
                int j=neighbors[n*k+i];
                if(j<0)break;
                float4 q=pose[j];
                float x=p.x-q.x,y=p.y-q.y;
                if(x*x+y*y>2.00001f)continue;
                float u=x*co+y*si,w=y*co-x*si;
                float r=x*q.z+y*q.w,t=y*q.z-x*q.w;
                float ac=co*q.z+si*q.w,as=si*q.z-co*q.w;
                float m=fmaxf(fabsf(u),fabsf(w)),other=fmaxf(fabsf(r),fabsf(t));
                float overlap=.5f*(1+fabsf(ac)+fabsf(as))-fmaxf(m,other);
                if(overlap<=0.f)continue;
                float nx,ny;
                bool owner=m>other || (m==other && i<j);
                float a=owner?co:q.z,s=owner?si:q.w;
                float xproj=owner?u:r,yproj=owner?w:t;
                if(fabsf(xproj)>=fabsf(yproj)){
                    nx=copysignf(1.f,xproj)*a;ny=copysignf(1.f,xproj)*s;
                }else{
                    nx=-copysignf(1.f,yproj)*s;ny=copysignf(1.f,yproj)*a;
                }
                fx+=nx*overlap;fy+=ny*overlap;
                float dr=.5f*(ac*as/fmaxf(smoothing,fabsf(as))-as*ac/fmaxf(smoothing,fabsf(ac)));
                torque+=overlap*((owner?y*nx-x*ny:0.f)-dr);
                err+=.5f*overlap*overlap;
            }
            v.x=.905f*v.x+.104f*fx;
            v.y=.905f*v.y+.104f*fy;
            v.z=.86f*v.z+.071f*torque;
            p.x+=fminf(.012f,fmaxf(-.012f,v.x));
            p.y+=fminf(.012f,fmaxf(-.012f,v.y));
            p.z+=fminf(.014f,fmaxf(-.014f,v.z));
            if(iteration==steps-1)energy[index]=err;
        }
        __syncthreads();
    }
    if(i<n){positions[index]=p;velocities[index]=v;}
}

