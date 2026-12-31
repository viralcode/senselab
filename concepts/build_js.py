from pathlib import Path
s=Path('network.js').read_text().replace('ExperienceNet','GrowingNet').replace('this.keys=keys;', 'this.size=0;this.labels=[];this.keys=keys;').replace('Float64Array(40)','Float64Array(4*this.size)').replace('Float64Array(10)','Float64Array(this.size)').replace('<10;','<this.size;').replace('*10+', '*this.size+').replace('i<this.size;i++','i<10;i++')
s=s.replace('  create(id){','''  addLabel(name){
    if(this.labels.includes(name))return this.labels.indexOf(name)
    const old=this.size++
    this.labels.push(name)
    for(const n of this.nodes.values()){
      const v=new Float64Array(4*this.size)
      for(let j=0;j<4;j++)v.set(n.v.subarray(j*old,(j+1)*old),j*this.size)
      n.v=v
      for(const key of ['z','evidence']){
        const a=new Float64Array(this.size);a.set(n[key]);n[key]=a
      }
      n.target.push(0)
    }
    return old
  }
  learn(id,name){
    const c=this.addLabel(name)
    const y=Array(this.size).fill(0);y[c]=1
    return this.teach(id,y)
  }
  create(id){''')
Path('growing.js').write_text(s)
