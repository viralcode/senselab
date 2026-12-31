const presets=[
  {name:'Fleet dispatch',label:'Learn a vehicle and a region from two call signs.', questions:['Kestrel to Harbor','Atlas to Summit','Merlin to Orchard'],rows:[
    ['Kestrel to Summit','Drone | North'],
    ['Kestrel to Orchard','Drone | West'],
    ['Atlas to Orchard','Truck | West'],
    ['Atlas to Harbor','Truck | East'],
    ['Merlin to Harbor','Plane | East'],
    ['Merlin to Summit','Plane | North'],
    ['Otter to Summit','Boat | North'],
    ['Otter to Ridge','Boat | South'],
    ['Atlas to Ridge','Truck | South'],
    ['Kestrel to Ridge','Drone | South']
  ]},
  {name:'Support desk',label:'Route a short message to a team.',questions:['I need a refund for my damaged order','My password reset link expired','Where is my delivery?'],rows:[
    ['Refund for a broken item','Returns'],['Return a damaged item','Returns'],['I want to return my order','Returns'],
    ['Invoice for my order','Billing'],['A payment is missing from my invoice','Billing'],['Update my payment card','Billing'],
    ['I cannot log in to my account','Access'],['I need a password reset','Access'],['My password link is missing','Access'],
    ['I lost my tracking link','Delivery'],['Delivery of my package is late','Delivery'],['Tracking for my order','Delivery']
  ]},
  {name:'Tiny language',label:'Combine invented words into a color and a shape.',questions:['kiv mip','kiv tov','dax mip'],rows:[
    ['dax mip','Red | Circle'],['kiv tov','Blue | Triangle'],['dax tov','Red | Triangle']
  ]}
];
if(typeof module!=='undefined'&&module.exports)module.exports=presets;
