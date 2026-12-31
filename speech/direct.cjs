// Same pooling/forward messages, same local rehearsal. Stop cross-episode
// gradients so an episode can receive gradients only from its own example.
// Diagnostic control, not gradient descent on the original joint objective.
const fs=require('fs'),vm=require('vm');
const src=fs.readFileSync('network.js','utf8'),match='if(e.node.g){';
if(src.split(match).length!==2)throw Error("unexpected source");
module.exports=vm.runInThisContext(src.replace(match,'if(e.node.g && e.node.x===q.x){').split("if(typeof module")[0]+'\nExperienceNet');
