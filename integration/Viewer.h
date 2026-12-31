#pragma once

// Only used inside the host's Draw callback. Do not wait on the inference
// lock here. The finished preview carries its own resolution-scaled markers.
static void drawLivePoints(Props in,const OfxRectD& r,const Points& points,bool useSuite,double brushRadius=0) {
    OfxDrawContextHandle context=nullptr;
    if(useSuite) {
        context=static_cast<OfxDrawContextHandle>(pointer(in,kOfxInteractPropDrawContext));
        if(!context) return;
    } else if(!wglGetCurrentContext()) return;
    auto scale=[&](int axis) {
        double v=1.;
        if(prop->propGetDouble(in,kOfxInteractPropPixelScale,axis,&v)!=kOfxStatOK || !(v>0.)) return 1.;
        return v;
    };
    const double sx=scale(0),sy=scale(1);
    if(!useSuite) {
        glPushAttrib(GL_CURRENT_BIT|GL_ENABLE_BIT|GL_POLYGON_BIT);
        glDisable(GL_DEPTH_TEST);
        glDisable(GL_CULL_FACE);
        glDisable(GL_TEXTURE_2D);
        glDisable(GL_LIGHTING);
        glPolygonMode(GL_FRONT_AND_BACK,GL_FILL);
    }
    auto polygon=[&](OfxRGBAColourF color,const OfxPointD* vertices,int count) {
        if(useSuite) {
            drawSuite->setColour(context,&color);
            drawSuite->draw(context,kOfxDrawPrimitivePolygon,vertices,count);
        } else {
            glColor4f(color.r,color.g,color.b,color.a);
            glBegin(GL_POLYGON);
            for(int i=0;i<count;++i) glVertex2d(vertices[i].x,vertices[i].y);
            glEnd();
        }
    };
    constexpr OfxRGBAColourF white{1,1,1,1},dark{.03f,.03f,.03f,1};
    constexpr OfxRGBAColourF green{.02f,.61f,.22f,1},red{.9f,.09f,.22f,1};
    for(const auto& point:points) {
        double x=r.x1+(r.x2-r.x1)*point.x/1e6;
        double y=r.y2-(r.y2-r.y1)*point.y/1e6;
        auto disk=[&](double radius,OfxRGBAColourF color) {
            OfxPointD path[24];
            for(int i=0;i<24;++i) {
                double angle=i*6.283185307179586/24;
                path[i]={x+radius*sx*std::cos(angle),y+radius*sy*std::sin(angle)};
            }
            polygon(color,path,24);
        };
        auto bar=[&](double dx,double dy) {
            dx*=sx;
            dy*=sy;
            OfxPointD rect[]={{x-dx,y-dy},{x+dx,y-dy},{x+dx,y+dy},{x-dx,y+dy}};
            polygon(white,rect,4);
        };
        disk(8,dark);
        disk(7,white);
        disk(5.75,point.add?green:red);
        bar(3.5,1);
        if(point.add) bar(1,3.5);
    }
    if(brushRadius>0 && !points.empty()){
        auto last=points.back();
        double x=r.x1+(r.x2-r.x1)*last.x/1e6;
        double y=r.y2-(r.y2-r.y1)*last.y/1e6;
        for(int i=0;i<48;++i){
            double angle=i*6.283185307179586/48,dx=brushRadius*std::cos(angle),dy=brushRadius*std::sin(angle);
            OfxPointD box[]={{x+dx-sx,y+dy-sy},{x+dx+sx,y+dy-sy},{x+dx+sx,y+dy+sy},{x+dx-sx,y+dy+sy}};
            polygon(i%2?white:dark,box,4);
        }
    }
    if(!useSuite) glPopAttrib();
}
