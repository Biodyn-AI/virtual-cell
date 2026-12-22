# Saved source observations only; no simulation or fitting.
args <- commandArgs(trailingOnly=TRUE)
stopifnot(length(args)==2L)
d <- read.csv(args[1]); stopifnot(nrow(d)==68L)
blue <- "#21618c"; orange <- "#b65b17"; green <- "#287a57"
png(args[2],width=650,height=528,res=82,type="quartz",bg="white",pointsize=10.5)
par(mfrow=c(2,1),mar=c(4.0,4.8,2.0,1),oma=c(3.0,0,2.0,0),
    mgp=c(2.8,.6,0),las=1,bty="l",tck=-.015,family="sans")
matplot(d$time,d[c("ATP_relative","ADP_relative","PCr_relative")],type="l",
        col=c(blue,orange,green),lty=c(1,2,3),lwd=2,
        xlab="",ylab="Value / stress-start value",ylim=c(0,max(d$ADP_relative,1)))
abline(h=1,col="#aaaaaa",lty=3)
mtext("(a) Native energy coordinates",side=3,adj=0,font=2)
legend("topleft",c("ATP","ADP","PCr"),col=c(blue,orange,green),
       lty=c(1,2,3),lwd=2,horiz=TRUE,bty="n",cex=.9)
matplot(d$time,d[c("AMPK_phospho_fraction","reporter_phospho_fraction")],type="l",
        col=c(blue,orange),lty=c(1,2),lwd=2,xlab="Stress time (source coordinate)",
        ylab="Source phosphorylated fraction",ylim=c(0,1.02))
mtext("(b) AMPK and its reporter",side=3,adj=0,font=2)
legend("bottomright",c("AMPK","AMPKAR"),col=c(blue,orange),lty=c(1,2),
       lwd=2,bty="n",cex=.9)
mtext("AMPK nominal source reference",outer=TRUE,side=3,line=.5,font=2,cex=1.1)
mtext("Calcium reset + glycolysis reduction; lines connect saved samples.",
      outer=TRUE,side=1,line=.7,cex=.8)
mtext("Unfitted source model; no physical-unit mapping or experimental validation.",
      outer=TRUE,side=1,line=1.7,cex=.8)
invisible(dev.off())
