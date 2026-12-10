import assert from "node:assert/strict";
import { registerHooks } from "node:module";
import { test } from "node:test";
import { Bone, Group, Quaternion, Vector3 } from "../tools/web/static/vendor/three/three.module.min.js";

const three = new URL("../tools/web/static/vendor/three/three.module.min.js", import.meta.url).href;
registerHooks({resolve(specifier, context, next) {
  return specifier === "three" ? {url:three, shortCircuit:true} : next(specifier,context);
}});
const { createBoneInspection } = await import("../tools/web/static/js/retarget-inspection.js");

function fixture() {
  const mesh=new Group(), bones=[];
  for(const x of [0, 2]) {
    const base=new Bone(), tip=new Bone();
    base.position.x=x;
    tip.position.y=1;
    mesh.add(base);
    base.add(tip);
    bones.push(base,tip);
  }
  const asset={kind:"fbx",clone:()=>mesh,getRig:()=>({manualBones:bones}),releaseClone(){}};
  const view=createBoneInspection(asset,null);
  view.align([new Vector3(1,0,0),new Vector3(0,1,0),new Vector3(0,0,1)],new Vector3());
  const correction=angle=>({rotation:[0,0,angle],translation:[0,0,0]});
  return {view,correction};
}

function close(actual, x, y) {
  assert.ok(actual.distanceTo(new Vector3(x,y,0)) < 1e-9, actual.toArray().join(","));
}

test("switching joints, changing the view basis, and resetting one joint preserve other corrections", () => {
  const {view,correction}=fixture();
  const first=new Map([[0,correction(90)]]);
  view.setCorrections(first);
  view.begin(2,"rotate");
  close(view.pose().positions[1],-1,0);
  view.end();
  view.setCorrections(new Map([...first,[2,correction(-90)]]));
  close(view.pose().positions[1],-1,0);
  close(view.pose().positions[3],3,0);

  view.align([new Vector3(1,0,0),new Vector3(0,1,0),new Vector3(0,0,1)],new Vector3(1,0,0));
  close(view.pose().positions[1],-2,0);
  close(view.pose().positions[3],2,0);
  view.setCorrections(new Map([[2,correction(-90)]]));
  close(view.pose().positions[1],-1,1);
  close(view.pose().positions[3],2,0);
});

test("a temporary probe layers on accumulated corrections and exits without replacing them", () => {
  const {view,correction}=fixture();
  view.setCorrections(new Map([[0,correction(90)],[2,correction(-90)]]));
  view.begin(2,"move");
  const camera={getWorldQuaternion:q=>q.copy(new Quaternion())};
  view.drag(1,0,camera,.25);
  close(view.pose().positions[1],-1,0);
  close(view.pose().positions[3],3.25,0);
  view.drag(1,0,camera,.25);
  close(view.pose().positions[3],3.25,0);
  view.end();
  close(view.pose().positions[1],-1,0);
  close(view.pose().positions[3],3,0);
});
