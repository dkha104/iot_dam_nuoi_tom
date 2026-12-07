// Preload only for verification under the project's no-deletion policy.
// Preserve camera test image artifacts instead of performing their unlink cleanup.
const fs=require('node:fs');
const {syncBuiltinESMExports}=require('node:module');
fs.promises.unlink=async path=>{console.log('Retained test artifact:',String(path));};
syncBuiltinESMExports();
