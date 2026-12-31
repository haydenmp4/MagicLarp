#pragma once
// Estimate a safe interior prompt from the displayed matte for a new correction.
static std::string interiorPoints(const ml::Bytes& a,int w,int h){
    int best=0,bx=0,by=0;
    auto sample=[&](int x,int y){return a[size_t(y)*w+x];};
    int step=std::max(1,std::min(w,h)/40);
    for(int y=step/2;y<h;y+=step)for(int x=step/2;x<w;x+=step){
        if(sample(x,y)<200)continue;
        int score=0;
        for(int r=1;r<std::min(w,h)/3;r+=step){
            if(x-r<0||y-r<0||x+r>=w||y+r>=h||sample(x-r,y)<160||sample(x+r,y)<160||
               sample(x,y-r)<160||sample(x,y+r)<160)break;
            score++;
        }
        if(score>best){best=score;bx=x;by=y;}
    }
    return best?packPoints({{fraction((bx+.5)/w),fraction((by+.5)/h),true}}):"";
}
static void applyInk(Effect e,int layer,int frame,ml::Bytes& a,int w,int h,int full){
    auto ink=textParam(e,key("ink",layer));
    if(ink.empty())return;
    std::replace(ink.begin(),ink.end(),';',' ');
    std::istringstream stream(ink);
    int f,span,kind,size,hard,power;
    std::string path;
    ml::Bytes original;
    while(stream>>f>>span>>kind>>size>>hard>>power>>path){
        if(std::abs(double(f)-frame)>span)continue;
        auto dots=decode(path);
        if(dots.empty())continue;
        if(original.empty())original=a;
        double radius=std::clamp(.5*size*w/full,.75,250.);
        int left=w,top=h,right=0,bottom=0;
        for(auto& d:dots){
            d.x=std::min(w-1,int((d.x/1e6)*w));d.y=std::min(h-1,int((d.y/1e6)*h));
            left=std::min(left,d.x);top=std::min(top,d.y);right=std::max(right,d.x);bottom=std::max(bottom,d.y);
        }
        int rim=int(radius)+1;
        left=std::max(0,left-rim);top=std::max(0,top-rim);
        right=std::min(w-1,right+rim);bottom=std::min(h-1,bottom+rim);
        int pitch=right-left+1;
        ml::Bytes coverage(size_t(pitch)*(bottom-top+1),0);
        auto dab=[&](int cx,int cy){
            for(int y=std::max(cy-rim,top);y<=std::min(cy+rim,bottom);++y)
            for(int x=std::max(cx-rim,left);x<=std::min(cx+rim,right);++x){
                double r=std::hypot(x-cx,y-cy);
                auto& c=coverage[(y-top)*pitch+x-left];
                c=std::max(c,(unsigned char)(255*std::clamp((radius+.5-r)/std::max(.5,radius*(1-.01*hard)),0.,1.)));
            }
        };
        if(kind==7||kind==8){
            if(kind==7){
                auto p=dots.front(),q=dots.back();
                dots={p,{q.x,p.y,true},q,{p.x,q.y,true}};
            }
            for(int y=top;y<=bottom;++y){
                std::vector<int> cuts;
                Point last=dots.back();
                for(auto p:dots){
                    if((last.y>y)!=(p.y>y))cuts.push_back(p.x+(y-p.y)*(last.x-p.x)/(last.y-p.y));
                    last=p;
                }
                std::sort(cuts.begin(),cuts.end());
                for(size_t j=1;j<cuts.size();j+=2)
                    for(int x=cuts[j-1];x<=cuts[j];++x)coverage[(y-top)*pitch+x-left]=255;
            }
        }else{
            Point last=dots.front();
            for(auto p:dots){
                int count=std::max(1,int(std::hypot(p.x-last.x,p.y-last.y)/std::max(.7,radius*.25)));
                for(int i=1;i<=count;++i)dab(last.x+(p.x-last.x)*i/count,last.y+(p.y-last.y)*i/count);
                last=p;
            }
        }
        for(int y=top;y<=bottom;++y)for(int x=left;x<=right;++x){
            float opacity=coverage[(y-top)*pitch+x-left]*std::clamp(power,0,100)/25500.f;
            size_t n=size_t(y)*w+x;
            int val=kind==6?original[n]:kind==4?0:255;
            if(kind==5){
                int t0=0;
                for(int dy=-1;dy<=1;++dy)for(int dx=-1;dx<=1;++dx)
                    t0+=original[std::clamp(y+dy,0,h-1)*w+std::clamp(x+dx,0,w-1)];
                val=t0/9;
            }
            a[n]=(unsigned char)std::round(a[n]*(1-opacity)+val*opacity);
        }
    }
}
static void undoLegacyStroke(Effect e){
    int layer=selected(e);
    if(get(e,"locked",layer))return;
    auto state=instance(e);
    auto id=key("ink",layer);
    auto raw=textParam(e,id);
    if(raw.empty())return;
    auto i=raw.rfind(';',raw.size()-2);
    raw.erase(i==std::string::npos?0:i+1);
    auto ps=paramSet(e);
    check(params->paramEditBegin(ps,"Magic Larp brush"));
    try{
        saveText(e,id,raw);set(e,"view",2);revision(e,state);
    }catch(...){params->paramEditEnd(ps);throw;}
    params->paramEditEnd(ps);
}
